#!/usr/bin/env bash
# Creates the two Container Apps. Run once, after the ci-cd workflow has pushed the first images.
set -euo pipefail
source "$(dirname "$0")/settings.sh"
az extension add --name containerapp --upgrade --yes

for repo in dq-api dq-ui; do
  az acr repository show -n "$ACR_NAME" --image "$repo:latest" -o none ||
    { echo "Image $repo:latest is not in the registry yet: wait for the ci-cd workflow on the default branch." >&2; exit 1; }
done

ID="$(az identity show -n "$RUNTIME_IDENTITY" -g "$RG" --query id -o tsv)"
SERVER="$ACR_NAME.azurecr.io"
ref() { echo "keyvaultref:https://$KV_NAME.vault.azure.net/secrets/$1,identityref:$ID"; }

create() {  # name, port, cpu, memory, extra secret name, env var for it
  if [ -n "$(az containerapp list -g "$RG" --query "[?name=='$1'].name" -o tsv)" ]; then
    echo "$1 already exists, skipping."
    return
  fi
  az containerapp create -n "$1" -g "$RG" --environment "$ENV_NAME" \
    --image "$SERVER/$1:latest" --registry-server "$SERVER" --registry-identity "$ID" --user-assigned "$ID" \
    --ingress external --target-port "$2" --cpu "$3" --memory "$4" --min-replicas 0 --max-replicas 1 \
    --secrets "anthropic-key=$(ref anthropic-api-key)" "access=$(ref "$5")" \
    --env-vars ANTHROPIC_API_KEY=secretref:anthropic-key "$6=secretref:access" -o none
}
create dq-api 8000 1.5 3.0Gi api-token DQ_API_TOKEN
create dq-ui 8501 2.0 4.0Gi ui-password DQ_UI_PASSWORD

url() { echo "https://$(az containerapp show -n "$1" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)"; }
echo
echo "UI:        $(url dq-ui)"
echo "API docs:  $(url dq-api)/docs"
echo "Health:    $(url dq-api)/health"
echo "UI password: az keyvault secret show --vault-name $KV_NAME -n ui-password --query value -o tsv"
echo "API token:   az keyvault secret show --vault-name $KV_NAME -n api-token --query value -o tsv"
