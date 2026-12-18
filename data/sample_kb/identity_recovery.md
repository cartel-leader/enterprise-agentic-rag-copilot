# Aurevix identity recovery desk guide

## Replacing an authenticator
When the old phone still works, add the new authenticator in Identity Center and complete a test sign-in before removing the old phone.
For a lost phone, call the IT Service Desk immediately and ask for the old authenticator registration to be revoked.
If no registered factor remains, book a live identity check with the Service Desk and bring a company photo badge.

## Temporary access
After a successful live identity check, the desk can issue a Bridge Pass for MFA enrollment.
A Bridge Pass expires after 20 minutes or its first successful use, whichever comes first.
The pass cannot open a mailbox or approve a privileged role request.
An expired pass requires a new live identity check.

## Sign-in diagnostics
ID-214 indicates that the authenticator clock is out of sync. Enable automatic date and time on the phone, then try one new code.
ID-241 indicates a revoked authenticator. Re-enroll a verified device through Identity Center.
If a sign-in approval arrives without a login attempt, deny it and report an unsolicited prompt to Security Operations.
