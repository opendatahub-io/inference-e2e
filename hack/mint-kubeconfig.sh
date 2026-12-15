#!/usr/bin/env bash
# Mint a short-lived ServiceAccount token via the gha-token-broker
# (GitHub Actions OIDC -> broker -> SA token scoped to LWE CRUD +
# secrets:get) and write a kubeconfig for it. Shared by the e2e jobs'
# environment up/down steps.
#
# usage: hack/mint-kubeconfig.sh <kubeconfig-path> [ttl-seconds]
#   <kubeconfig-path>  where to write the kubeconfig (e.g. /tmp/cluster.kc)
#   [ttl-seconds]      token lifetime, default 14400 (4h); teardown uses 600
set -euo pipefail

KC="${1:?usage: mint-kubeconfig.sh <kubeconfig-path> [ttl-seconds]}"
TTL="${2:-14400}"

TOKEN=$(gha-token --ttl "$TTL")
umask 077
cat > "$KC" <<KCEOF
apiVersion: v1
kind: Config
clusters:
- name: cluster
  cluster:
    server: https://${KUBERNETES_SERVICE_HOST}:${KUBERNETES_SERVICE_PORT_HTTPS:-443}
    certificate-authority: /var/run/secrets/kubernetes.io/serviceaccount/ca.crt
users:
- name: e2e
  user:
    token: ${TOKEN}
contexts:
- name: e2e
  context:
    cluster: cluster
    user: e2e
current-context: e2e
KCEOF
chmod 600 "$KC"
