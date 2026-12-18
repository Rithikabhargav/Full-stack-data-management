# Deployment

The platform runs as two containers on **Azure Container Apps**, built and deployed by **GitHub Actions**.

| App | Image target | Port | Size | Replicas | Access control |
|---|---|---|---|---|---|
| `dq-api` | `api` (FastAPI + Uvicorn) | 8000 | 1.5 vCPU, 3 GiB | 0 to 1 | `X-API-Key` header (`DQ_API_TOKEN`) |
| `dq-ui` | `ui` (Streamlit) | 8501 | 2.0 vCPU, 4 GiB | 0 to 1 | Password page (`DQ_UI_PASSWORD`) |

Both scale to zero when idle, so there is no compute charge between demos; the first request after an idle period waits for a cold start while the models load.

## From notebook to cloud

| Step | In this project |
|---|---|
| Notebook to script | The training notebook (`docs/notebook/DQ_Recommender_AG_News.html`) was refactored into the `dq/` package; the trained weights are saved in `artifacts/` |
| Script to web service | `api/main.py` (FastAPI) for systems, `app.py` (Streamlit) for people, both calling `dq/` |
| Docker | One multi-stage `Dockerfile`: a shared base (Python 3.11 slim, CPU PyTorch, baked Sentence-BERT weights, non-root user) and two targets, `api` and `ui` |
| Cloud | Azure Container Registry, Container Apps, Key Vault, managed identities, GitHub Actions with OIDC |

## Azure resources (created by `deploy/1_azure_setup.sh`)

| Resource | Name | Purpose |
|---|---|---|
| Resource group | `dq-rg` (Canada Central) | Holds everything; delete it to remove the deployment |
| Container Registry | `dqacr<id>` (Basic) | Stores the `dq-api` and `dq-ui` images, tagged with the commit SHA and `latest` |
| Key Vault | `dqkv<id>` (RBAC) | `anthropic-api-key`, `api-token`, `ui-password` |
| Managed identity | `dq-runtime` | Used by the running apps: `AcrPull` on the registry, `Key Vault Secrets User` on the vault |
| Managed identity | `dq-github` | Used by GitHub Actions: `AcrPush`, `Contributor` on the resource group; federated credential for the default branch |
| Container Apps environment | `dq-env` | Hosts both apps, with Log Analytics |

## First deployment

Run in Azure Cloud Shell (Bash) inside a clone of the repository:

```bash
gh auth login
bash deploy/1_azure_setup.sh      # asks for the Claude API key (hidden input); generates the API token and UI password
```

The script registers the resource providers, creates the resources above, grants the permissions, stores the secrets, trusts GitHub Actions on the default branch (no stored password) and sets the repository variables `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `AZURE_RG` and `ACR_NAME`. It is safe to run again.

Then:

1. Merge to the default branch, or run the `ci-cd` workflow by hand, and wait for it to pass. It pushes the first images.
2. `bash deploy/2_create_apps.sh` (once). It creates both Container Apps with Key Vault secret references and prints the URLs.
3. Read the generated credentials:
   ```bash
   az keyvault secret show --vault-name <kv> -n ui-password --query value -o tsv
   az keyvault secret show --vault-name <kv> -n api-token  --query value -o tsv
   ```

## CI/CD pipeline (`.github/workflows/ci-cd.yml`)

| Trigger | Jobs |
|---|---|
| Pull request | `test` (pytest), `build-and-deploy` up to the smoke test only |
| Push to the default branch, or manual run | Everything, then push and update the apps |

1. **test**: Python 3.11, CPU PyTorch, `requirements-api.txt` and `requirements-dev.txt`, `python -m pytest tests -q`.
2. **Build images**: `docker build --target api` and `--target ui`.
3. **Smoke test**: start both containers, wait for `/health` and `/_stcore/health`, upload `sample_data/ag_news_dirty_sample.csv` to `/v1/audit`, and assert 7,866 rows and grade B.
4. **Sign in to Azure** with OIDC (`azure/login`), no client secret.
5. **Push** each image as `:<commit sha>` and `:latest`, then `az containerapp update --image <registry>/<app>:<sha>`. Each update creates a new revision.

## Operations

| Task | Command |
|---|---|
| See URLs | `az containerapp show -n dq-ui -g dq-rg --query properties.configuration.ingress.fqdn -o tsv` |
| Logs | `az containerapp logs show -n dq-api -g dq-rg --follow` |
| Roll back | `az containerapp revision list -n dq-api -g dq-rg -o table`, then `az containerapp update -n dq-api -g dq-rg --image <registry>/dq-api:<previous sha>` |
| Rotate the Claude key | `az keyvault secret set --vault-name <kv> -n anthropic-api-key --value <new>`, then restart the revision |
| Keep a warm replica (no cold start) | `az containerapp update -n dq-api -g dq-rg --min-replicas 1` (costs money while idle) |
| Remove everything | `az group delete -n dq-rg` |

## Security summary

- Secrets exist only in Key Vault; the apps read them through a managed identity and secret references.
- GitHub Actions uses a federated credential limited to the default branch.
- The API compares tokens in constant time (`hmac.compare_digest`); the UI password gate runs before any data or model is loaded.
- Containers run as a non-root user; the Sentence-BERT model loads offline.
- Request limits: 50 MB uploads, 20,000 texts per call, 500 pairs per judge call.
- Article text sent to the LLM leaves Azure. For restricted data, remove the Claude key and the duplicate review falls back to people.

## Local and single-host options

- `docker compose up --build`: both containers with a shared volume for the LLM decision cache.
- [deployment-strategy.md](deployment-strategy.md) and [deployment-strategy.pdf](deployment-strategy.pdf): the earlier comparison of hosting options (Cloud Run, Azure Container Apps, AWS, Hugging Face Spaces, a VM, Kubernetes), with sizing and cost estimates.
