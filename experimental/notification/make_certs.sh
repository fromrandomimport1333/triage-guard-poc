#!/usr/bin/env bash
# Generate a TEST certificate authority, the broker certificate and two client
# certificates (mutual TLS) for the notification demo, plus a "rogue" CA and
# client used only by the wrong-certificate failure demo.
#
# Output: $TRIAGE_CERT_DIR (default ~/.triage-guard/certs), OUTSIDE the repo.
# Keys are chmod 600. Test material only: never use it on a real vehicle.
#
#   ./make_certs.sh            # create what is missing
#   ./make_certs.sh --force    # regenerate everything
set -euo pipefail

DIR="${TRIAGE_CERT_DIR:-$HOME/.triage-guard/certs}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
mkdir -p "$DIR"
DIR="$(cd "$DIR" && pwd -P)"
case "$DIR/" in "$REPO"/*) echo "refusing: $DIR is inside the repo ($REPO)" >&2; exit 1;; esac

if [[ "${1:-}" == "--force" ]]; then rm -f "$DIR"/*.crt "$DIR"/*.key "$DIR"/*.csr "$DIR"/*.srl "$DIR"/*.ext; fi
umask 077
cd "$DIR"

newkey() { openssl genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-256 -out "$1" 2>/dev/null; }

make_ca() {  # name CN
  [[ -f "$1.crt" ]] && return 0
  newkey "$1.key"
  openssl req -x509 -new -key "$1.key" -sha256 -days 365 -subj "/O=TRIAGE-GUARD test/CN=$2" \
    -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -out "$1.crt"
}

make_leaf() {  # name CN ca usage [san]
  [[ -f "$1.crt" ]] && return 0
  newkey "$1.key"
  openssl req -new -key "$1.key" -subj "/O=TRIAGE-GUARD test/CN=$2" -out "$1.csr"
  {
    echo "basicConstraints=critical,CA:FALSE"
    echo "keyUsage=critical,digitalSignature"
    echo "extendedKeyUsage=$4"
    [[ -n "${5:-}" ]] && echo "subjectAltName=$5"
  } > "$1.ext"
  openssl x509 -req -in "$1.csr" -CA "$3.crt" -CAkey "$3.key" -CAcreateserial -sha256 -days 90 \
    -extfile "$1.ext" -out "$1.crt" 2>/dev/null
  rm -f "$1.csr" "$1.ext"
}

make_ca ca "TRIAGE-GUARD Test CA"
make_leaf server localhost ca serverAuth "DNS:localhost,IP:127.0.0.1"
make_leaf vehicle triage-vehicle ca clientAuth
make_leaf dashboard triage-dashboard ca clientAuth
# Wrong-certificate demo material: a CA the broker and clients do NOT trust.
make_ca rogue-ca "Rogue Test CA"
make_leaf rogue-server localhost rogue-ca serverAuth "DNS:localhost,IP:127.0.0.1"
make_leaf rogue-client triage-vehicle rogue-ca clientAuth

chmod 600 "$DIR"/*.key
chmod 644 "$DIR"/*.crt
for c in server vehicle dashboard; do openssl verify -CAfile ca.crt "$c.crt" >/dev/null; done
echo "certificates in $DIR:"
ls -l "$DIR" | awk 'NR>1{print "  "$1, $NF}'
