# 2 - Train and evaluate WSI classifiers

## Preliminary operations

All the commands below must be run from the main repository folder, in the same terminal session: several steps store values in shell variables that later steps reuse (see [Resuming in a new terminal](#resuming-in-a-new-terminal)).

Open the main repository folder in the terminal and check that you are in the right place:

```bash
# Must print the step folder, its handler and its requirements file
ls -d 2-abmil 2-abmil/requirements.txt 2-abmil/main.py 2-abmil/upstream/main.py
```

Create the folder that will hold the generated YAML files and the source archive (it is not tracked by git, so it is missing on a fresh clone):

```bash
mkdir -p dhcli
```

### Install and configure `dhcli`

If it's not been already done:
* install `dhcli` using the [Digitalhub installation instructions](https://scc-digitalhub.github.io/docs/0.15/cli/installation/)
* register your instance's configuration by running these commands (more details about them on the [documentation page](https://scc-digitalhub.github.io/docs/0.15/cli/usage/)):

```bash
export DHCORE_ENDPOINT='<your_endpoint>'
dhcli register -e <endpoint_name> "$DHCORE_ENDPOINT"
dhcli login -e <endpoint_name>
```

## Create or get the project

Use the same project as step 1, since this step reads the feature artifacts that step 1 produced (remember to place the actual name in place of `<project_name>`).

```bash
# Creates a variable with the chosen project name
export PROJECT_NAME='<project_name>'

# Creates the project with the specified name (fails harmlessly if it already exists)
dhcli create projects -n "$PROJECT_NAME"

# Checks if the project exists
dhcli get projects "$PROJECT_NAME"
```

## Select the classifier and input artifacts

### Classifier preset

Choose a preset. The default, `abmil`, trains an ABMIL classifier on CONCH v1.5 patch features. For PRISM or TITAN, the input feature artifacts must contain the slide embeddings produced by step 1 with the corresponding extraction preset.

```bash
# Select here the classifier preset: abmil, mean, max, prism or titan
export CLASSIFIER_PRESET=abmil

case "$CLASSIFIER_PRESET" in
  abmil)
    MODE=patch
    TILE_POOLING=abmil
    FEATURE_SUBDIR=20x_512px_0px_overlap/features_conch_v15
    OUTPUT_ARTIFACT_NAME=2-abmil-conch-v15-results
    RUN_NAME=patch_features_conch_v15_abmil_np2000_h4_hd256_hid512_do02
    ;;
  mean|max)
    MODE=patch
    TILE_POOLING="$CLASSIFIER_PRESET"
    FEATURE_SUBDIR=20x_512px_0px_overlap/features_conch_v15
    OUTPUT_ARTIFACT_NAME="2-${CLASSIFIER_PRESET}-results"
    RUN_NAME="patch_${CLASSIFIER_PRESET}_example"
    ;;
  prism)
    MODE=slide
    TILE_POOLING=abmil
    FEATURE_SUBDIR=20x_224px_0px_overlap/slide_features_prism
    OUTPUT_ARTIFACT_NAME=2-prism-results
    RUN_NAME=slide_prism_example
    ;;
  titan)
    MODE=slide
    TILE_POOLING=abmil
    FEATURE_SUBDIR=20x_512px_0px_overlap/slide_features_titan
    OUTPUT_ARTIFACT_NAME=2-titan-results
    RUN_NAME=slide_titan_example
    ;;
  *)
    printf 'Unknown classifier preset: %s\n' "$CLASSIFIER_PRESET" >&2
    unset MODE TILE_POOLING FEATURE_SUBDIR OUTPUT_ARTIFACT_NAME RUN_NAME
    ;;
esac

# Check the selected values: none of them may be empty
echo "mode=$MODE pooling=$TILE_POOLING subdir=$FEATURE_SUBDIR output=$OUTPUT_ARTIFACT_NAME run=$RUN_NAME"
```

Steps 2-inference, 3 and 4 read the artifact `2-abmil-conch-v15-results`, so the default `abmil` preset is the one the rest of the pipeline expects.

### Input feature artifacts

Each of the three input artifacts must contain `labels.csv` and `.h5` feature files under the selected `FEATURE_SUBDIR`.

Set these names to the artifact names in your project (the defaults are the step 1 output names):

```bash
export TRAIN_ARTIFACT_NAME=1-trident-features-train
export VAL_ARTIFACT_NAME=1-trident-features-val
export INTERNAL_TEST_ARTIFACT_NAME=1-trident-features-internal-test
```

> **Pick versions that match the preset.** Step 1 logs every extraction preset to the same artifact names, so the latest version of `1-trident-features-train` contains the features of the *last* preset run in step 1. If you ran, for example, `prism` after `conch` in step 1, the latest version has no `features_conch_v15` folder and the job fails while checking its inputs. In that case use the key of the right version instead of the latest one.

To get a list of all the versions of each artifact, run:

```bash
dhcli list -p "$PROJECT_NAME" artifacts -n "$TRAIN_ARTIFACT_NAME"
dhcli list -p "$PROJECT_NAME" artifacts -n "$VAL_ARTIFACT_NAME"
dhcli list -p "$PROJECT_NAME" artifacts -n "$INTERNAL_TEST_ARTIFACT_NAME"
```

To assign the key of the latest version of each artifact to a variable (it will be needed to launch the job), run these commands. The last line prints every key so you can check that none of them is empty:

```bash
export TRAIN_FEATURES_KEY=$(dhcli get -p "$PROJECT_NAME" artifacts -n "$TRAIN_ARTIFACT_NAME" | awk '/^Key:/ {print $2}')
export VAL_FEATURES_KEY=$(dhcli get -p "$PROJECT_NAME" artifacts -n "$VAL_ARTIFACT_NAME" | awk '/^Key:/ {print $2}')
export INTERNAL_TEST_FEATURES_KEY=$(dhcli get -p "$PROJECT_NAME" artifacts -n "$INTERNAL_TEST_ARTIFACT_NAME" | awk '/^Key:/ {print $2}')

# Check: every line must show a store://... key
env | grep -E '^(TRAIN|VAL|INTERNAL_TEST)_FEATURES_KEY='
```

To use a specific version instead, run `dhcli get -p "$PROJECT_NAME" artifacts <artifact_ID>` and export its key by hand, for example `export TRAIN_FEATURES_KEY='store://...'`.

## Function declaration

### First run or source changes

The function source is uploaded to the platform as a zip archive. Create it (again) on the first run and every time the code in `2-abmil/` changes.

The archive must contain the **contents** of `2-abmil/` at its root (`main.py`, `upstream/`, `requirements.txt`, ...), not the `2-abmil/` folder itself: the handler `main:train_abmil` is looked up as `main.py` at the root of the extracted archive, and it runs `upstream/main.py` from the folder next to it. From the main repository folder run:

```bash
rm -f dhcli/2-abmil-source.zip
(cd 2-abmil && zip -r ../dhcli/2-abmil-source.zip . -x '__pycache__/*' '*/__pycache__/*' '*.pyc' '.ipynb_checkpoints/*')

# Check: main.py and upstream/main.py must be listed without a 2-abmil/ prefix
unzip -l dhcli/2-abmil-source.zip
```

Upload the archive:

```bash
dhcli upload -p "$PROJECT_NAME" artifact \
  -n 2-abmil-source -f dhcli/2-abmil-source.zip
```

Then check that the upload ran successfully with the command

```bash
dhcli get -p "$PROJECT_NAME" -o yaml artifacts -n 2-abmil-source
```

Its path on the S3 datalake can be found in the "spec > path" entry; place this path in the `SOURCE_PATH` variable, then check that it points to the zip file:

```bash
export SOURCE_PATH=$(dhcli get -p "$PROJECT_NAME" -o yaml artifacts -n 2-abmil-source | awk '/^  path:/ {print $2; exit}')

# Check: must print an s3://... path ending in .zip
echo "$SOURCE_PATH"
```

The following block validates that `PROJECT_NAME` and `SOURCE_PATH` are set and that it's run from the main repository folder, then creates a function YAML using the zipped source and the dependencies from `2-abmil/requirements.txt`. It registers the `2-abmil` function and then fetches its details. Running it again registers a new version of the function.

```bash
(
set -e
: "${PROJECT_NAME:?PROJECT_NAME is not set}"
: "${SOURCE_PATH:?SOURCE_PATH is not set}"
case "$SOURCE_PATH" in
  s3://*.zip) ;;
  *) echo "SOURCE_PATH does not look like an s3://...zip path: $SOURCE_PATH" >&2; exit 1 ;;
esac
if [ ! -r 2-abmil/requirements.txt ]; then
  echo "2-abmil/requirements.txt not found: run this from the main repository folder" >&2
  exit 1
fi
mkdir -p dhcli

cat > dhcli/2-abmil.yaml <<YAML
kind: python
name: 2-abmil
project: "$PROJECT_NAME"
spec:
  python_version: PYTHON3_11
  source:
    lang: python
    source: "zip+$SOURCE_PATH"
    handler: main:train_abmil
  requirements:
YAML

while IFS= read -r requirement || [ -n "$requirement" ]; do
  requirement="${requirement%$'\r'}"
  case "$requirement" in
    ''|\#*) continue ;;
  esac
  printf '    - "%s"\n' "$requirement" >> dhcli/2-abmil.yaml
done < 2-abmil/requirements.txt

dhcli create -p "$PROJECT_NAME" functions -f dhcli/2-abmil.yaml
dhcli get -p "$PROJECT_NAME" functions -n 2-abmil
)
```

### All the runs

Check that the function is correctly registered on the platform with

```bash
dhcli get -p "$PROJECT_NAME" functions -n 2-abmil
```

To store the ID of the latest version of the function in a variable (needed by the build and the job), run the following command:

```bash
export FUNCTION_ID=$(dhcli get -p "$PROJECT_NAME" functions -n 2-abmil | awk '/^ID:/ {print $2}')

# Check: must print a non-empty ID
echo "$FUNCTION_ID"
```

## Function building

Create a YAML file in the path `dhcli/2-abmil-build.yaml` with the build instructions and resources. The `instructions` install `git`, needed by the `trident @ git+https://...` line of `2-abmil/requirements.txt`, and the OpenSlide and OpenCV system libraries that TRIDENT loads:

```bash
cat > dhcli/2-abmil-build.yaml <<'YAML'
spec:
  instructions:
    - "apt-get update && apt-get install -y git libopenslide0 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*"
  resources:
    cpu: "8"
    mem: "16Gi"
    disk: "20Gi"
YAML
```

Then start the build with

```bash
# Starts to build the function from the created YAML
: "${FUNCTION_ID:?FUNCTION_ID is not set}"
dhcli run -p "$PROJECT_NAME" -i "$FUNCTION_ID" \
  -f dhcli/2-abmil-build.yaml python+build
```

`dhcli run` only prints "Created successfully." and not the ID of the run: get it from the list of runs (the most recent one, with kind `python+build:run`). Check the progress of the build until its state is `COMPLETED`, and inspect the logs if needed:

```bash
# Check until the state of the build run is COMPLETED
dhcli list -p "$PROJECT_NAME" runs

# Follow the logs of the build run
dhcli log -p "$PROJECT_NAME" -f "<build-run-id>"
```

**Do not launch the job until the build is `COMPLETED`.**

## Function running

Select an available one-GPU profile. `dhcli` has no dedicated command for this, but the profile names are part of the environment configuration printed by `dhcli config`. To list them run:

```bash
# Profiles available on the current environment; add `| grep -v shared` to hide the shared variants
dhcli config | awk -F= '/^K8S_RESOURCE_PROFILES=/ {print $2}' | tr ',' '\n'
```

Pick a `1x...` profile and set it below:

```bash
export GPU_PROFILE=1xrtx6000pro

# Check: must print the chosen profile, meaning it exists on this environment
dhcli config | awk -F= '/^K8S_RESOURCE_PROFILES=/ {print $2}' | tr ',' '\n' | grep -x "$GPU_PROFILE"
```

The job downloads all three input artifacts in full. Step 1 logs its whole output folder (patch coordinates, thumbnails and features of every encoder run with that preset), so the artifacts can be much larger than the feature files alone. Check the size of the input artifacts and raise `JOB_DISK` if needed.

```bash
# Disk for the training job, in GiB
export JOB_DISK=20
```

The following block refuses to submit the job when any of the values it needs is empty, then writes `dhcli/2-abmil-job.yaml` and launches the job.

```bash
(
set -e
for variable in PROJECT_NAME FUNCTION_ID GPU_PROFILE JOB_DISK \
                TRAIN_FEATURES_KEY VAL_FEATURES_KEY INTERNAL_TEST_FEATURES_KEY \
                MODE TILE_POOLING FEATURE_SUBDIR OUTPUT_ARTIFACT_NAME RUN_NAME; do
  if [ -z "${!variable}" ]; then
    echo "$variable is not set" >&2
    exit 1
  fi
done
mkdir -p dhcli

cat > dhcli/2-abmil-job.yaml <<YAML
spec:
  inputs:
    train_features: "$TRAIN_FEATURES_KEY"
    val_features: "$VAL_FEATURES_KEY"
    internal_test_features: "$INTERNAL_TEST_FEATURES_KEY"
  parameters:
    output_artifact_name: "$OUTPUT_ARTIFACT_NAME"
    feature_subdir: "$FEATURE_SUBDIR"
    mode: "$MODE"
    tile_pooling: "$TILE_POOLING"
    num_patches: 2000
    seed: 1234
    run_name: "$RUN_NAME"
    epochs: 40
    patience: 8
    batch_size: 8
    eval_batch_size: 16
    num_workers: 4
    lr: 0.0003
    weight_decay: 0.0001
    hidden_dim: 512
    dropout: 0.2
    n_heads: 4
    head_dim: 256
    use_scheduler: true
    no_gated: false
  profile: "$GPU_PROFILE"
  resources:
    cpu: "8"
    mem: "32Gi"
    gpu: "1"
    disk: "${JOB_DISK}Gi"
YAML

dhcli run -p "$PROJECT_NAME" -i "$FUNCTION_ID" \
  -f dhcli/2-abmil-job.yaml python+job
)
```

For mean/max pooling, `num_patches` is ignored (all tiles are pooled). For mean/max pooling and for PRISM/TITAN slide embeddings, the attention-head and gating settings (`n_heads`, `head_dim`, `no_gated`) do not affect the classifier; the remaining optimizer and MLP parameters still apply.

Check the run state and follow the run's logs using its ID (taken from the list, kind `python+job:run`):

```bash
dhcli list -p "$PROJECT_NAME" runs
dhcli log -p "$PROJECT_NAME" -f "<training-run-id>"
```

When the job is `COMPLETED`, the results are available as the artifact named by `OUTPUT_ARTIFACT_NAME`:

```bash
dhcli get -p "$PROJECT_NAME" artifacts -n "$OUTPUT_ARTIFACT_NAME"
```

The result artifact contains the best checkpoint, configuration, history, metrics, summary, validation and internal-test prediction CSVs, and the keys of the input artifacts (`input_artifacts.json`). Steps 2-inference, 3 and 4 read it as `2-abmil-conch-v15-results`.

## Resuming in a new terminal

The variables set above only live in the terminal where they were created. To resume in a new terminal (for example to launch the job after a long build), from the main repository folder:

1. `export PROJECT_NAME='<project_name>'`
2. re-run the preset block in [Classifier preset](#classifier-preset)
3. re-run the artifact-name and key-export blocks in [Input feature artifacts](#input-feature-artifacts) (or re-export the specific keys you chose)
4. re-run the `FUNCTION_ID` export in [Function declaration > All the runs](#all-the-runs)
5. re-run the `GPU_PROFILE` and `JOB_DISK` exports in [Function running](#function-running)

There is no need to upload the source, register the function or build it again.
