"""A passkey made of software, for tests: it makes real keys and real signatures, as a phone or laptop would."""
import base64
import hashlib
import json
import secrets

import cbor2
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from sqlalchemy.orm import Session

from ekido_platform.admin_lock import make_setup_code


def b64(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


class SoftPasskey:
    def __init__(self, site, *, verified=True):
        self.site, self.verified, self.count = site, verified, 0
        self.key, self.id = ec.generate_private_key(ec.SECP256R1()), secrets.token_bytes(16)

    def _client(self, kind, challenge):
        return json.dumps({"type": kind, "challenge": challenge, "origin": self.site, "crossOrigin": False}).encode()

    def _authenticator(self, rp_id, extra=b"", flag=0):
        self.count += 1
        return hashlib.sha256(rp_id.encode()).digest() + bytes([0x01 | (0x04 if self.verified else 0) | flag]) + self.count.to_bytes(4, "big") + extra

    def create(self, options):
        numbers = self.key.public_key().public_numbers()
        cose = cbor2.dumps({1: 2, 3: -7, -1: 1, -2: numbers.x.to_bytes(32, "big"), -3: numbers.y.to_bytes(32, "big")})
        data = self._authenticator(options["rp"]["id"], bytes(16) + len(self.id).to_bytes(2, "big") + self.id + cose, 0x40)
        return {"id": b64(self.id), "rawId": b64(self.id), "type": "public-key", "clientExtensionResults": {}, "response": {
            "clientDataJSON": b64(self._client("webauthn.create", options["challenge"])),
            "attestationObject": b64(cbor2.dumps({"fmt": "none", "attStmt": {}, "authData": data}))}}

    def get(self, options):
        data, client = self._authenticator(options["rpId"]), self._client("webauthn.get", options["challenge"])
        signature = self.key.sign(data + hashlib.sha256(client).digest(), ec.ECDSA(hashes.SHA256()))
        return {"id": b64(self.id), "rawId": b64(self.id), "type": "public-key", "clientExtensionResults": {}, "response": {
            "clientDataJSON": b64(client), "authenticatorData": b64(data), "signature": b64(signature), "userHandle": None}}


class Admin:
    """A signed-in admin's browser: opens the area with a setup code and a new passkey, then makes changes that are confirmed."""

    def __init__(self, client, site, email):
        self.client, self.site, self.email, self.headers, self.passkey = client, site, email, {"Origin": site}, SoftPasskey(site)

    def post(self, path, body=None):
        return self.client.post("/v1/admin/lock" + path, json=body, headers=self.headers)

    def set_up(self, passkey=None):
        passkey = passkey or self.passkey
        with Session(self.client.app.state.engine) as session:
            code = make_setup_code(session, self.email)
        asked = self.post("/setup/options", {"setup_code": code}).json()
        return self.post("/setup", {"challenge_id": asked["challenge_id"], "credential": passkey.create(asked["options"]), "setup_code": code, "name": "Test"})

    def open(self, passkey=None):
        asked = self.post("/open/options").json()
        return self.post("/open", {"challenge_id": asked["challenge_id"], "credential": (passkey or self.passkey).get(asked["options"])})

    def confirmation(self, method, path, content="", passkey=None):
        asked = self.post("/confirm/options", {"method": method, "path": path, "body": content}).json()
        return json.dumps({"challenge_id": asked["challenge_id"], "credential": (passkey or self.passkey).get(asked["options"])})

    def change(self, method, path, body=None):
        content = "" if body is None else json.dumps(body)
        headers = {**self.headers, "Content-Type": "application/json", "X-Ekido-Confirm": self.confirmation(method, path, content)}
        return self.client.request(method, path, content=content, headers=headers)
