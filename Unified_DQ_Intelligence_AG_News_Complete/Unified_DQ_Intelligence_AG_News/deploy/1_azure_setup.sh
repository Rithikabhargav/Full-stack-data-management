#!/usr/bin/env bash
# One-time Azure setup. Run in Azure Cloud Shell (Bash) inside the cloned repository, after `gh auth login`.
# Safe to run again if it stops half-way.
set -euo pipefail
source "$(dirname "$0")/settings.sh"

gh auth status >/dev/null
REPO="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
echo "Repository: $REPO | subscription: $SUB_ID | region: $LOCATION"

echo "== Resource providers (a few minutes the first time)"
for p in Microsoft.App Microsoft.OperationalInsights Microsoft.ContainerRegistry Microsoft.KeyVault Microsoft.ManagedIdentity; do
  az provider register --namespace "$p" --wait
done
az extension add --name containerapp --upgrade --yes

echo "== Resource group, registry, Key Vault, identities"
az group create -n "$RG" -l "$LOCATION" -o none
az acr show -n "$ACR_NAME" -g "$RG" -o none 2>/dev/null ||
  az acr create -n "$ACR_NAME" -g "$RG" -l "$LOCATION" --sku Basic -o none
az keyvault show -n "$KV_NAME" -g "$RG" -o none 2>/dev/null ||
  az keyvault create -n "$KV_NAME" -g "$RG" -l "$LOCATION" --enable-rbac-authorization true -o none
az identity create -n "$RUNTIME_IDENTITY" -g "$RG" -l "$LOCATION" -o none
az identity create -n "$DEPLOY_IDENTITY" -g "$RG" -l "$LOCATION" -o none

ACR_ID="$(az acr show -n "$ACR_NAME" -g "$RG" --query id -o tsv)"
KV_ID="$(az keyvault show -n "$KV_NAME" -g "$RG" --query id -o tsv)"
RG_ID="$(az group show -n "$RG" --query id -o tsv)"
RUNTIME_PID="$(az identity show -n "$RUNTIME_IDENTITY" -g "$RG" --query principalId -o tsv)"
DEPLOY_PID="$(az identity show -n "$DEPLOY_IDENTITY" -g "$RG" --query principalId -o tsv)"
MY_ID="$(az ad signed-in-user show --query id -o tsv)"

grant() {  # object-id, principal-type, role, scope
  local out try
  for try in 1 2 3 4 5 6; do
    if out="$(az role assignment create --assignee-object-id "$1" --assignee-principal-type "$2" \
              --role "$3" --scope "$4" -o none 2>&1)"; then return 0; fi
    case "$out" in *RoleAssignmentExists*) return 0 ;; esac
    sleep 20  # a new identity takes a moment to become visible
  done
  echo "$out" >&2
  return 1
}

echo "== Permissions"
grant "$RUNTIME_PID" ServicePrincipal AcrPull "$ACR_ID"
grant "$RUNTIME_PID" ServicePrincipal "Key Vault Secrets User" "$KV_ID"
grant "$DEPLOY_PID" ServicePrincipal AcrPush "$ACR_ID"
grant "$DEPLOY_PID" ServicePrincipal Contributor "$RG_ID"
grant "$MY_ID" User "Key Vault Secrets Officer" "$KV_ID"

echo "== Container Apps environment"
az containerapp env show -n "$ENV_NAME" -g "$RG" -o none 2>/dev/null ||
  az containerapp env create -n "$ENV_NAME" -g "$RG" -l "$LOCATION" -o none

echo "== Secrets"
put_secret() {  # name, value  (retries while the new permission propagates)
  local try
  for try in $(seq 1 15); do
    if az keyvault secret set --vault-name "$KV_NAME" -n "$1" --value "$2" -o none 2>/dev/null; then return 0; fi
    echo "   waiting for Key Vault permission..."
    sleep 20
  done
  az keyvault secret set --vault-name "$KV_NAME" -n "$1" --value "$2" -o none
}
read -rsp "Paste the Claude API key (input is hidden), then press Enter: " CLAUDE_KEY
echo
[ -n "$CLAUDE_KEY" ] || { echo "Empty key, stopping." >&2; exit 1; }
put_secret anthropic-api-key "$CLAUDE_KEY"
unset CLAUDE_KEY
have_secret() { az keyvault secret show --vault-name "$KV_NAME" -n "$1" -o none 2>/dev/null; }
have_secret api-token || put_secret api-token "$(openssl rand -hex 24)"
have_secret ui-password || put_secret ui-password "$(openssl rand -hex 8)"

echo "== Trust GitHub Actions on the default branch of $REPO (no password stored)"
read -r OWNER OWNER_ID NAME REPO_ID BRANCH CREATED <<<"$(gh api "repos/$REPO" \
  --jq '[.owner.login, .owner.id, .name, .id, .default_branch, .created_at] | join(" ")')"
if [[ "$CREATED" > "2026-07-15" ]]; then  # newer repositories put numeric ids into the token subject
  DEFAULT_SUBJECT="repo:${OWNER}@${OWNER_ID}/${NAME}@${REPO_ID}:ref:refs/heads/${BRANCH}"
else
  DEFAULT_SUBJECT="repo:${OWNER}/${NAME}:ref:refs/heads/${BRANCH}"
fi
SUBJECT="${SUBJECT:-$DEFAULT_SUBJECT}"
echo "Subject: $SUBJECT"
az identity federated-credential create --name github-default-branch --identity-name "$DEPLOY_IDENTITY" -g "$RG" \
  --issuer https://token.actions.githubusercontent.com --subject "$SUBJECT" \
  --audiences api://AzureADTokenExchange -o none

echo "== GitHub repository variables (identifiers, not secrets)"
gh variable set AZURE_CLIENT_ID --repo "$REPO" --body "$(az identity show -n "$DEPLOY_IDENTITY" -g "$RG" --query clientId -o tsv)"
gh variable set AZURE_TENANT_ID --repo "$REPO" --body "$(az account show --query tenantId -o tsv)"
gh variable set AZURE_SUBSCRIPTION_ID --repo "$REPO" --body "$SUB_ID"
gh variable set AZURE_RG --repo "$REPO" --body "$RG"
gh variable set ACR_NAME --repo "$REPO" --body "$ACR_NAME"

echo
echo "DONE. Next: merge the pull request (or run the ci-cd workflow by hand on $BRANCH),"
echo "wait until it is green, then run: bash deploy/2_create_apps.sh"
