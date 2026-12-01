#!/bin/sh
# Build docker/Dockerfile with kaniko inside an UNPRIVILEGED container (RunAI pod, Kubernetes job: no docker daemon, no user namespaces) and push it to Docker Hub.
# Run it in the kaniko "debug" image (it has a shell; the plain executor image has none), from the repository root mounted at $CONTEXT:
#   runai workspace submit NAME -i gcr.io/kaniko-project/executor:v1.23.2-debug -p <project> --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-limit 64G --preemptibility preemptible \
#       --command -- /busybox/sh /myhome/tomohub/docker/kaniko_build.sh
# kaniko replaces the filesystem of the container it runs in: only ever run it in its own throwaway job, never in a working session.
# Environment: TAG (default lfbarba/tomohub:0.1), CONTEXT (default /myhome/tomohub), CREDS (a Docker config.json with an access token; default /myhome/.dockerhub/config.json), PUSH=0 builds only.
set -eu
TAG=${TAG:-lfbarba/tomohub:0.1}
CONTEXT=${CONTEXT:-/myhome/tomohub}
CREDS=${CREDS:-/myhome/.dockerhub/config.json}
mkdir -p /kaniko/.docker
if [ "${PUSH:-1}" = 1 ]; then
    cp "$CREDS" /kaniko/.docker/config.json
    echo "[kaniko_build] will push $TAG (credentials copied, not shown)"
    PUSHARG=""
else
    echo "[kaniko_build] build only (PUSH=0)"
    PUSHARG="--no-push"
fi
exec /kaniko/executor --context "dir://$CONTEXT" --dockerfile "$CONTEXT/docker/Dockerfile" --destination "$TAG" $PUSHARG \
     --snapshot-mode=redo --compressed-caching=false --push-retry 3 --verbosity info
