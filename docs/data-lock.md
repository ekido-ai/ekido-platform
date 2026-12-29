# Locking customer rows in the database

Apply migration 0013 first. Empty `DATA_KEY_WRAP` (the default) leaves new rows readable. On a server install the `kms` extra and set
`DATA_KEY_WRAP=kms` with KMS Encrypt and Decrypt access (`KMS_KEY_ID=alias/ekido-data`, `KMS_REGION=ap-south-1` by default).
For local tests use `DATA_KEY_WRAP=local` with a persistent age secret in `LOCAL_WRAP_IDENTITY`. Keep the wrapping key separate from
the database and available for restores. Losing it makes locked rows unreadable.

Once all writers use the same wrapper, run `python -m ekido_platform.data_lock --dry-run` to count plain files, then
`python -m ekido_platform.data_lock` to lock them. Each file is checked before commit. Rerunning skips locked files.

A new logical dump alone cannot reveal locked uploads, generated examples or combined training rows. Hashes, sizes, counts and
other metadata remain readable. The running Platform can still read the rows and the training device receives them. Earlier dumps
still contain readable rows. This setting covers only the Platform database.
