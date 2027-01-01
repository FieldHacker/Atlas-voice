#!/bin/bash
#
# Deploy origin/main to this Pi. Exit codes: 0 updated or already current,
# 1 the update failed and was rolled back, 2 the rollback failed too (manual
# repair), 3 refused because this checkout has local work a reset would destroy.

set -e

cd "$(dirname "$(readlink -f "$0")")"

# systemd loads atlas.env for the service, not for this script. Read the one
# value needed here: the file also holds the API key, so it is never sourced,
# exported or printed. As with systemd, the last assignment wins and the value
# may be quoted. A value already in the environment takes precedence.
settle_seconds_from_env_file() {
    local env_file=~/.config/atlas/atlas.env
    [ -r "$env_file" ] || return 0
    sed -n -E "s/^[[:space:]]*ATLAS_UPDATE_SETTLE_SECONDS[[:space:]]*=[[:space:]]*[\"']?([^\"']*)[\"']?[[:space:]]*\$/\\1/p" \
        "$env_file" | sed -E 's/[[:space:]]+$//' | tail -n 1
}
SETTLE_SECONDS=${ATLAS_UPDATE_SETTLE_SECONDS:-$(settle_seconds_from_env_file)}
SETTLE_SECONDS=${SETTLE_SECONDS:-20}
if ! [[ "$SETTLE_SECONDS" =~ ^[0-9]+$ ]]; then
    # seq would print nothing, and the health check would pass without waiting.
    echo "Ignoring ATLAS_UPDATE_SETTLE_SECONDS: it must be a whole number. Using 20."
    SETTLE_SECONDS=20
fi

# Loading the wake model can take several seconds on the Pi, so a crash can
# happen after a short check passes, and a Restart= policy can bring a
# crash-looping service back before a single is-active check notices. Require
# the service to stay active, with no automatic restarts, for the whole window.
service_healthy() {
    local restarts_before
    restarts_before=$(systemctl show -p NRestarts --value atlas-room)

    for _ in $(seq "$SETTLE_SECONDS"); do
        sleep 1
        systemctl is-active --quiet atlas-room || return 1
    done

    [ "$(systemctl show -p NRestarts --value atlas-room)" = "$restarts_before" ]
}

install_requirements() {
    [ ! -f requirements.txt ] || .venv/bin/pip install -r requirements.txt
}

# git reset --hard discards edits to tracked files, drops local commits from
# the branch, and overwrites untracked files that the new commit also tracks.
# List any of that so the update can refuse instead of destroying it.
local_work() {
    local new_commit=$1
    git status --porcelain --untracked-files=no
    git rev-list "$new_commit..HEAD" | sed 's/^/local commit not on origin\/main: /'
    comm -12 \
        <(git ls-files --others --exclude-standard | sort) \
        <(git ls-tree -r --name-only "$new_commit" | sort) \
        | sed 's/^/untracked file the update would overwrite: /'
}

OLD_COMMIT=$(git rev-parse HEAD)

git fetch origin

NEW_COMMIT=$(git rev-parse origin/main)

if [ "$OLD_COMMIT" = "$NEW_COMMIT" ]; then
    echo "Atlas already current"
    exit 0
fi

echo "Atlas update found"
echo "Old commit: $OLD_COMMIT"
echo "New commit: $NEW_COMMIT"

LOCAL_WORK=$(local_work "$NEW_COMMIT")
if [ -n "$LOCAL_WORK" ]; then
    echo "Not updating: this checkout has local work that the update would destroy."
    echo "$LOCAL_WORK"
    echo "Push it to a branch (or discard it deliberately), then run update.sh again."
    exit 3
fi

git reset --hard "$NEW_COMMIT"

if ! install_requirements; then
    # The service has not been restarted, so the old version is still running;
    # put its code and dependencies back before anything restarts it.
    echo "Installing requirements failed. Restoring $OLD_COMMIT..."
    git reset --hard "$OLD_COMMIT"
    install_requirements || echo "Warning: could not reinstall the previous requirements."
    exit 1
fi

sudo systemctl restart atlas-room

if service_healthy; then
    echo "Atlas updated successfully"
    exit 0
fi

echo "Atlas failed after update. Rolling back..."

git reset --hard "$OLD_COMMIT"

install_requirements || echo "Warning: could not reinstall the previous requirements."

sudo systemctl restart atlas-room

if service_healthy; then
    echo "Rollback successful"
    exit 1
fi

echo "Rollback failed. Atlas requires manual repair."
exit 2
