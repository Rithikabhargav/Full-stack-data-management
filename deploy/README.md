# `deploy/`: Azure deployment scripts

| File | Run | What it does |
|---|---|---|
| `settings.sh` | (sourced) | Shared names: region `canadacentral`, resource group `dq-rg`, registry, Key Vault, identities |
| `1_azure_setup.sh` | once | Providers, resource group, registry, Key Vault, identities and roles, Container Apps environment, secrets, GitHub OIDC trust and repository variables |
| `2_create_apps.sh` | once, after the first CI run | Creates `dq-api` and `dq-ui` with Key Vault secret references and prints the URLs |

```bash
# Azure Cloud Shell (Bash), inside a clone of the repository
gh auth login
bash deploy/1_azure_setup.sh      # asks for the Claude API key
# merge to the default branch and wait for the ci-cd workflow to pass
bash deploy/2_create_apps.sh
```

Later merges update the apps automatically. API calls need the header `X-API-Key`; the UI asks for a password. Both are generated into Key Vault. Remove everything with `az group delete -n dq-rg`.

Full guide: [../docs/deployment.md](../docs/deployment.md).
