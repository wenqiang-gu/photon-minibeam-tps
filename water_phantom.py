"""Square-field water measurement: inspect, prepare, collect, or forward.

Edit the settings below. Prepare with --project projects/water-phantom, execute
its TOPAS job externally, then collect or forward from that saved project."""
from copy import deepcopy
from minibeam.workflow import water
from minibeam.workflow.collection import collect_saved_run
from minibeam.workflow.cli import parse_stage_arguments, dispatch


# EDITABLE SETTINGS
# Water boundaries: X/Z centered on zero; entrance Y=0, downstream face Y=size.
PHANTOM_SIZE_MM = 200.0
PHANTOM_SPACING_MM = 2.0
SSD_MM = 1000.0
# Square field side length at the water entrance surface (at SSD_MM).
# Controls native bixel coverage and MLC/jaw openings.
# Must be an integer multiple of BIXEL_WIDTH_MM.
FIELD_SIZE_MM = 100.0 # 20.0, 40.0, 100.0, 150.0, 200.0
BIXEL_WIDTH_MM = 5.0
# One perpendicular beam, with planning isocenter at the entrance center.
# Combined mode simulates the entire tiled field in ONE job.

SOURCE_TYPE = 'phase_space'  # 'point' uses the existing empirical spectrum
# Ordered distinct history batches, not particle splits sharing original histories.
# Applies only to SOURCE_TYPE = "phase_space".
# "field": replay particles projected into the selected bixels.
# "all_forward": replay every downstream particle in the original-history prefix.
# "outside_field": replay the downstream complement of the selected bixel union.
# It excludes projected bixels, NOT a physical target volume. Requires combined
# execution, like all_forward. Empty histories still count in normalization.
# Scatter during transport is included in all three modes.
# all_forward also requires combined execution; hardware defines irradiation.
# HISTORIES_PER_JOB counts original histories, not selected particles.
PHASE_SPACE_SELECTION = "all_forward"
# In all_forward/outside_field, retain each outside-bixel particle with this
# probability and divide its weight by that probability. 1.0 disables roulette.
PHASE_SPACE_OUTSIDE_FIELD_SURVIVAL_PROBABILITY = 0.1
# Validate the TOPAS replay file before transport (also point-source replay).
# Disable only for an unchanged replay pair already checked successfully.
# TOPAS requires this when PhaseSpaceIncludeEmptyHistories=True.
TOPAS_PHASE_SPACE_PRECHECK = False
PHASE_SPACE_FILE_BASES = [
    # '/Users/wgu/Local/photon-minibeam-tps/projects/phsp/VSM/step09',
    '/Users/wgu/Downloads/Virtual_Source_Model/virtual-source-model/runs/elekta_precise_6mv_mixed_q3_0p45_halfway_horn_sigy75_primary64_680m/step09',
]
# Total original histories (including empty histories) for the combined job;
# primary photons for point mode. NOT multiplied by the number of bixels.
HISTORIES_PER_JOB = 680_000_000
# Total batches initially prepared; add_batches.sh can append more later.
# Reuses saved source particles; only TOPAS transport seeds change.
NUMBER_OF_BATCHES = 200
RANDOM_SEED = 12345
TOPAS_FULL_STATISTICS = False  # True also reports Mean and Standard_Deviation
TOPAS_THREADS_PER_JOB = 8

# None selects the independent packaged water_config.toml.
# FIELD_SIZE_MM overrides its field.width_mm/height_mm without editing the TOML.
GEOMETRY_CONFIG = None
ENABLE_COLLIMATOR = True  # MLC/jaws retain their TOML settings
# Optional named downstream phase-space surfaces; [] disables recording.
# Device locations: "mlc_exit", "jaw_exit", "collimator_exit" (device must be enabled).
# Or: {"name": "reference", "location": "source_distance", "source_distance_mm": 757.01}
# Each recorder writes Binary .header/.phsp files separately for every batch.
PHASE_SPACE_RECORDERS = []
# PHASE_SPACE_RECORDERS = [
#     {"name": "collimator_exit", "location": "collimator_exit",
#      "offset_mm": 0.01, "size_mm": [300.0, 300.0]},
# ]
# PHASE_SPACE_RECORDERS = [
#     {
#         "name": "collimator_entrance",
#         "location": "source_distance",
#         "source_distance_mm": 656.99,
#         "size_mm": [300.0, 300.0],
#     },
# ]
DOSE_SPACING_MM = (0.5, 0.5, 0.5) # None: native spacing; optionally (dx, dy, dz) in mm
ENABLE_OPENGL = False
# Exposure of the combined field, in saved source units (not MU).
FORWARD_WEIGHT = 1.0


def planning_settings():
    """Capture editable planning inputs; saved-result stages never call this."""
    return deepcopy(water.WaterSettings(
        phantom_size_mm=PHANTOM_SIZE_MM,
        phantom_spacing_mm=PHANTOM_SPACING_MM,
        ssd_mm=SSD_MM,
        field_size_mm=FIELD_SIZE_MM,
        bixel_width_mm=BIXEL_WIDTH_MM,
        source_type=SOURCE_TYPE,
        phase_space_file_bases=PHASE_SPACE_FILE_BASES,
        phase_space_selection=PHASE_SPACE_SELECTION,
        phase_space_outside_field_survival_probability=PHASE_SPACE_OUTSIDE_FIELD_SURVIVAL_PROBABILITY,
        topas_phase_space_precheck=TOPAS_PHASE_SPACE_PRECHECK,
        histories_per_job=HISTORIES_PER_JOB,
        number_of_batches=NUMBER_OF_BATCHES, random_seed=RANDOM_SEED,
        topas_full_statistics=TOPAS_FULL_STATISTICS,
        topas_threads_per_job=TOPAS_THREADS_PER_JOB,
        geometry_config=GEOMETRY_CONFIG,
        enable_collimator=ENABLE_COLLIMATOR,
        phase_space_recorders=PHASE_SPACE_RECORDERS,
        dose_spacing_mm=DOSE_SPACING_MM,
        enable_opengl=ENABLE_OPENGL,
    ))


def inspect(project_dir):
    """Inspect the configured setup."""
    return water.inspect(planning_settings(), project_dir)


def prepare(project_dir):
    """Prepare portable TOPAS inputs; execution remains external."""
    return water.prepare(planning_settings(), project_dir)


def collect(project_dir, *, reader_workers=1):
    """Collect using saved planning and completed CSVs only."""
    return collect_saved_run(project_dir, "collect", reader_workers=reader_workers)


def forward(project_dir, *, reader_workers=1):
    """Reconstruct saved dose with the explicit exposure weights."""
    return collect_saved_run(project_dir, "forward", weight_per_bixel=FORWARD_WEIGHT,
                             reader_workers=reader_workers)


def parse_arguments(argv=None):
    return parse_stage_arguments(argv, description=__doc__, inspect_directory="projects/water-phantom")


def main(argv=None):
    dispatch(parse_arguments(argv), {"inspect": inspect, "prepare": prepare,
                                     "collect": collect, "forward": forward})


if __name__ == "__main__":
    main()
