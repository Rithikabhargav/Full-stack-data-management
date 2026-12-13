# Azure deployment

1. Azure Cloud Shell (Bash): `gh auth login`, clone the repository, `bash deploy/1_azure_setup.sh`.
2. Merge to the default branch. The `ci-cd` workflow tests, builds, smoke-tests and pushes the images.
3. `bash deploy/2_create_apps.sh` (once). Later merges update the apps automatically.

The Claude API key, the API token and the UI password are stored in Key Vault only.
API calls need the header `X-API-Key`; the UI asks for the password.
Both apps scale to zero when idle. Remove everything with `az group delete -n dq-rg`.
