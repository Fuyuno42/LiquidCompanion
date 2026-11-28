"""Provider-scoped credentials. Windows uses current-user DPAPI, other hosts use session memory."""

import hashlib
import os
import sys
import tempfile
from pathlib import Path


class CredentialError(ValueError):
    pass


ENV_KEYS = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY", "compatible": "COMPAT_API_KEY"}


class Credentials:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.session = {}

    def scope(self, name, options):
        endpoint = options.get("compatible_url", "").rstrip("/") if name == "compatible" else ""
        return name + "-" + hashlib.sha256(endpoint.encode()).hexdigest()[:16]

    def path(self, scope):
        return self.folder / ("credential-" + scope + ".dpapi")

    def read(self, name, options):
        if name not in ENV_KEYS:
            return ""
        scope = self.scope(name, options)
        if sys.platform == "win32" and self.path(scope).exists():
            try:
                import win32crypt

                return win32crypt.CryptUnprotectData(
                    self.path(scope).read_bytes(), None, None, None, 1
                )[1].decode()
            except Exception:
                raise CredentialError(
                    "Windows 无法解密此用户的凭据，请在设置中重新输入并保存。"
                ) from None
        if scope in self.session:
            return self.session[scope]
        # Do not forward an environment key to a different compatible endpoint.
        if name == "compatible" and options.get("compatible_url", "").rstrip("/") != os.getenv(
            "COMPAT_BASE_URL", ""
        ).rstrip("/"):
            return ""
        return os.getenv(ENV_KEYS[name], "")

    def save(self, name, options, key):
        key = key.strip()
        if not key or name not in ENV_KEYS:
            return
        scope = self.scope(name, options)
        if sys.platform != "win32":
            self.session[scope] = key
            return
        try:
            import win32crypt

            sealed = win32crypt.CryptProtectData(
                key.encode(), "LiquidCompanion", None, None, None, 1
            )
            self.folder.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.folder, suffix=".dpapi")
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(sealed)
                os.replace(tmp, self.path(scope))
            finally:
                Path(tmp).unlink(missing_ok=True)
        except Exception:
            raise CredentialError(
                "Windows DPAPI 凭据保存失败，请检查数据目录和当前用户权限。"
            ) from None
