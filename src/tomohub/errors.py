"""Structured errors: every raise says what went wrong, where, and what would work (tt_viewer D10)."""


class TomoHubError(Exception):
    def __init__(self, code: str, message: str, path: str = "", hint: str = ""):
        super().__init__(message)
        self.code, self.message, self.path, self.hint = code, message, path, hint

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "path": self.path, "hint": self.hint}
