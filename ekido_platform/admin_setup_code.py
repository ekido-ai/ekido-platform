"""Makes a one-time setup code for an admin's new passkey. Runs on the server only: `python -m ekido_platform.admin_setup_code <email>`.

Being able to run this is the proof: it needs access to the server and to the Platform's database. The code works for 15 minutes, once,
and only for someone signed in with that email. RUNBOOK (ekido-infra), "The admin area", has the exact command.
"""

from __future__ import annotations

import sys

from sqlalchemy.orm import Session

from . import accounts
from .admin_lock import make_setup_code


def main(argv: list[str]) -> int:
    from .main import Settings, create_engine_for

    if len(argv) != 1:
        print("usage: python -m ekido_platform.admin_setup_code <email>", file=sys.stderr)
        return 2
    settings = Settings()
    email = accounts.normalise_email(argv[0])
    if email not in {accounts.normalise_email(e) for e in settings.admin_emails if e.strip()}:
        print("This email is not in ADMIN_EMAILS.", file=sys.stderr)
        return 1
    with Session(create_engine_for(settings.database_url, settings)) as session:
        print(make_setup_code(session, email))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
