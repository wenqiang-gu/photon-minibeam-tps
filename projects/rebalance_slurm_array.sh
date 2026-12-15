#!/usr/bin/env bash
# Run on the Slurm login node.
set -euo pipefail

# Edit these settings before running. List new partitions in preferred fill
# order and put the source partition last if it should also run tasks.
JOB_ID=214940
SOURCE_PARTITION=defq
PARTITION_LIMITS=(
    dgxq=10
    dgx2q=6
    h100q=8
    rtx4090q=0
    defq=30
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
    (( apply == 0 )) || LC_ALL=C scontrol update "$@"
}

read_array_throttle() {
    local job_details
    job_details=$(LC_ALL=C scontrol -o show job "$JOB_ID") || return 1
    if [[ $job_details =~ ArrayTaskId=[^[:space:]]*%([0-9]+) ]]; then
        printf '%s\n' "${BASH_REMATCH[1]}"
    else
        printf '%s\n' -1
    fi
}

update_array_throttle() {
    local target=$1 observed
    if change_job "JobId=$JOB_ID" "ArrayTaskThrottle=$target"; then
        return 0
    fi

    # A parent update can succeed for the array record and report errors for
    # finished tasks in the same response.
    if observed=$(read_array_throttle) && [[ $observed == "$target" ]]; then
        printf 'Verified array %s throttle is %s after Slurm reported mixed results.\n' "$JOB_ID" "$target"
        return 0
    fi
    die "could not verify throttle $target for array $JOB_ID after Slurm returned an error"
}

move_task() {
    local index=$1 destination=$2 task_id="${JOB_ID}_$1"
    local fresh_queue record parent task_id_from_queue partition state reason

    if change_job "JobId=$task_id" "Partition=$destination"; then
        return 0
    fi

    fresh_queue=$(LC_ALL=C squeue --noheader --array --jobs="$JOB_ID" --states=all \
        --format='%F|%K|%P|%T|%r') || die "could not recheck $task_id after the failed update"

    while IFS='|' read -r parent task_id_from_queue partition state reason; do
        [[ $parent == "$JOB_ID" && $task_id_from_queue == "$index" ]] || continue
        if [[ $state != PENDING || $partition != "$SOURCE_PARTITION" ]]; then
            break
        fi
        case "$reason" in
            JobHeld*|*Dependency*|BeginTime) break ;;
        esac

        # If Slurm assigned this task its own record, address that numeric job ID.
        if record=$(LC_ALL=C scontrol -o show job "$task_id" 2>/dev/null) &&
            [[ " $record " == *" ArrayJobId=$JOB_ID "* &&
               " $record " == *" ArrayTaskId=$index "* &&
               " $record " == *" JobState=PENDING "* &&
               " $record " == *" Partition=$SOURCE_PARTITION "* &&
               $record =~ ^JobId=([0-9]+)[[:space:]] ]] &&
            [[ ${BASH_REMATCH[1]} != "$JOB_ID" ]]; then
            if change_job "JobId=${BASH_REMATCH[1]}" "Partition=$destination"; then
                return 0
            fi
        fi
        die "$task_id is still pending in $SOURCE_PARTITION, but Slurm rejected the move to $destination. Check 'scontrol --version' and 'scontrol -o show job $task_id'."
    done <<< "$fresh_queue"

    printf 'Queue changed while moving %s. Refreshing the plan before updating the throttle.\n' "$task_id" >&2
    return 75
}

rebalance() {
    local queue parent task partition state reason open reserve slot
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

    current_throttle=$(read_array_throttle) ||
        die "could not inspect array $JOB_ID"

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
                move_task "$task" "$partition" || return 75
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
        update_array_throttle "$target_throttle"
    fi
}

while :; do
    # Retry once from a fresh snapshot if a task changed during a move.
    rebalance || rebalance || die 'Queue changed twice during updates. Review squeue and rerun.'
    if (( interval == 0 || has_pending == 0 )); then
        break
    fi
    sleep "$interval"
done
