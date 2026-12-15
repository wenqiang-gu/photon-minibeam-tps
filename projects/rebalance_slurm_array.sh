#!/usr/bin/env bash
# Run on the Slurm login node.
set -euo pipefail

# Edit these settings before running. List new partitions in preferred fill
# order and put the source partition last if it should also run tasks.
JOB_ID=214940
SOURCE_PARTITION=defq
PARTITION_LIMITS=(
    dgxq=SET_ME
    h100q=SET_ME
    dgx2q=SET_ME
    defq=SET_ME
)
# Limits are concurrent jobs/tasks for your user. Use 0 to exclude a partition
# from slot calculations. Slurm's own limits govern where tasks can start.

usage() {
    printf 'Usage: %s [--job-id ARRAY_ID] [--apply [--watch SECONDS]]\n' "${0##*/}"
    printf 'Without --apply, print the planned changes once.\n'
}

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

apply=0
interval=0
while (( $# )); do
    case "$1" in
        --job-id)
            (( $# >= 2 )) || die '--job-id requires an array ID'
            JOB_ID=$2
            shift 2
            ;;
        --apply) apply=1; shift ;;
        --watch)
            (( $# >= 2 )) || die '--watch requires an interval in seconds'
            [[ $2 =~ ^[1-9][0-9]*$ ]] || die '--watch requires a positive integer'
            interval=$2
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

[[ $JOB_ID =~ ^[1-9][0-9]*$ ]] || die 'set JOB_ID to the numeric parent array ID'
(( interval == 0 || apply == 1 )) || die '--watch requires --apply'
partitions=()
limits=()
partition_count=0
for entry in "${PARTITION_LIMITS[@]}"; do
    [[ $entry =~ ^([[:alnum:]_.-]+)=(0|[1-9][0-9]{0,8})$ ]] ||
        die "set an integer limit for ${entry%%=*} in PARTITION_LIMITS (0 to skip)"
    partition=${BASH_REMATCH[1]}
    for (( slot=0; slot<partition_count; slot++ )); do
        [[ ${partitions[slot]} != "$partition" ]] || die "duplicate partition: $partition"
        [[ ${partitions[slot]} != "$SOURCE_PARTITION" ]] ||
            die 'put the source partition last in PARTITION_LIMITS'
    done
    partitions[partition_count]=$partition
    limits[partition_count]=${BASH_REMATCH[2]}
    partition_count=$((partition_count + 1))
done
(( partition_count > 0 )) || die 'configure at least one partition'

command -v squeue >/dev/null || die 'squeue is unavailable; run on the Slurm login node'
command -v scontrol >/dev/null || die 'scontrol is unavailable; run on the Slurm login node'
job_user=$(id -un)

change_job() {
    if (( apply )); then
        printf 'Applying:'
    else
        printf 'Dry run:'
    fi
    printf ' %q' scontrol update "$@"
    printf '\n'
    if (( apply )); then
        scontrol update "$@" || die 'Slurm rejected an update. Check squeue before rerunning.'
    fi
}

rebalance() {
    local queue job_details parent task partition state reason open reserve slot
    local array_active=0 pending_count=0 considered=0 source_index=0 current_throttle=-1
    local source_count=0
    local -a source_tasks=()
    local -a active=() assigned=()
    has_pending=0

    queue=$(LC_ALL=C squeue --noheader --array --user="$job_user" --states=all \
        --format='%F|%K|%P|%T|%r') || die 'could not read the Slurm queue'

    while IFS='|' read -r parent task partition state reason; do
        case "$state" in
            RUNNING|CONFIGURING|COMPLETING|SUSPENDED|STOPPED|RESIZING|SIGNALING|STAGE_OUT)
                for (( slot=0; slot<partition_count; slot++ )); do
                    if [[ ${partitions[slot]} == "$partition" ]]; then
                        active[slot]=$(( ${active[slot]:-0} + 1 ))
                        break
                    fi
                done
                if [[ $parent == "$JOB_ID" && $task =~ ^[0-9]+$ ]]; then
                    array_active=$((array_active + 1))
                fi
                ;;
            PENDING)
                [[ $parent == "$JOB_ID" && $task =~ ^[0-9]+$ ]] || continue
                pending_count=$((pending_count + 1))
                case "$reason" in
                    JobHeld*|*Dependency*|BeginTime) continue ;;
                esac
                if [[ $partition == "$SOURCE_PARTITION" ]]; then
                    source_tasks+=("$task")
                    source_count=$((source_count + 1))
                elif [[ $partition == *,* ]]; then
                    die "pending task ${JOB_ID}_$task has multiple eligible partitions: $partition"
                else
                    for (( slot=0; slot<partition_count; slot++ )); do
                        if [[ ${partitions[slot]} == "$partition" ]]; then
                            assigned[slot]=$(( ${assigned[slot]:-0} + 1 ))
                            break
                        fi
                    done
                fi
                ;;
        esac
    done <<< "$queue"

    printf 'Array %s: %d active, %d pending\n' "$JOB_ID" "$array_active" "$pending_count"
    (( pending_count > 0 )) || return 0
    has_pending=1

    job_details=$(LC_ALL=C scontrol -o show job "$JOB_ID") ||
        die "could not inspect array $JOB_ID"
    if [[ $job_details =~ ArrayTaskId=[^[:space:]]*%([0-9]+) ]]; then
        current_throttle=${BASH_REMATCH[1]}
    fi

    for (( slot=0; slot<partition_count; slot++ )); do
        partition=${partitions[slot]}
        open=$(( limits[slot] - ${active[slot]:-0} ))
        (( open >= 0 )) || open=0
        reserve=${assigned[slot]:-0}
        (( reserve <= open )) || reserve=$open
        printf '%s: %d active / %d limit, %d pending slots reserved\n' \
            "$partition" "${active[slot]:-0}" "${limits[slot]}" "$reserve"
        considered=$((considered + reserve))
        open=$((open - reserve))

        # Leave source tasks available for the earlier partitions first.
        while (( open > 0 && source_index < source_count )); do
            task=${source_tasks[$source_index]}
            if [[ $partition != "$SOURCE_PARTITION" ]]; then
                change_job "JobId=${JOB_ID}_$task" "Partition=$partition"
            fi
            source_index=$((source_index + 1))
            considered=$((considered + 1))
            open=$((open - 1))
        done
    done

    # Slurm applies this throttle across the whole array, including the source.
    local target_throttle=$((array_active + considered))
    if (( target_throttle == 0 )); then
        printf 'No available slots in configured partitions.\n'
    elif (( target_throttle == current_throttle )); then
        printf 'Array throttle is already %d.\n' "$target_throttle"
    else
        change_job "JobId=$JOB_ID" "ArrayTaskThrottle=$target_throttle"
    fi
}

while :; do
    rebalance
    if (( interval == 0 || has_pending == 0 )); then
        break
    fi
    sleep "$interval"
done
