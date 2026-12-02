# 3 - Collect results

This step reads the step 2 result artifact and collects its metrics and predictions into a report, logged as the `3-collection` artifact. It runs on CPU only.

## Preliminary operations

All the commands below must be run from the main repository folder, in the same terminal session: several steps store values in shell variables that later steps reuse (see [Resuming in a new terminal](#resuming-in-a-new-terminal)).

Open the main repository folder in the terminal and check that you are in the right place:

```bash
# Must print the step folder, its handler and its requirements file
ls -d 3-analysis 3-analysis/requirements.txt 3-analysis/main.py 3-analysis/upstream/collect.py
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

Use the same project as steps 1 and 2, since this step reads the artifact produced by step 2 (remember to place the actual name in place of `<project_name>`).

```bash
# Creates a variable with the chosen project name
export PROJECT_NAME='<project_name>'

# Creates the project with the specified name (fails harmlessly if it already exists)
dhcli create projects -n "$PROJECT_NAME"

# Checks if the project exists
dhcli get projects "$PROJECT_NAME"
```

## Input artifact

The job reads the step 2 result artifact. It can contain one run (as produced by step 2) or several run folders, each with its own `config.json`.

Set this name to the artifact name in your project (the default is the step 2 output name):

```bash
export TRAINING_RESULTS_ARTIFACT_NAME=2-abmil-conch-v15-results
```

To get a list of all the versions of the artifact, run:

```bash
dhcli list -p "$PROJECT_NAME" artifacts -n "$TRAINING_RESULTS_ARTIFACT_NAME"
```

To assign the key of the latest version to a variable (it will be needed to launch the job), run:

```bash
export TRAINING_RESULTS_KEY=$(dhcli get -p "$PROJECT_NAME" artifacts -n "$TRAINING_RESULTS_ARTIFACT_NAME" | awk '/^Key:/ {print $2}')

# Check: must print a store://... key (an empty value means the artifact was not found)
echo "$TRAINING_RESULTS_KEY"
```

To use a specific version instead, run `dhcli get -p "$PROJECT_NAME" artifacts <artifact_ID>` and export its key by hand, for example `export TRAINING_RESULTS_KEY='store://...'`.

## Function declaration

### First run or source changes

The function source is uploaded to the platform as a zip archive. Create it (again) on the first run and every time the code in `3-analysis/` changes.

The archive must contain the **contents** of `3-analysis/` at its root (`main.py`, `upstream/`, `requirements.txt`, ...), not the `3-analysis/` folder itself: the handler `main:collect_results` is looked up as `main.py` at the root of the extracted archive, and it runs `upstream/collect.py` from the folder next to it. From the main repository folder run:

```bash
rm -f dhcli/3-analysis-source.zip
(cd 3-analysis && zip -r ../dhcli/3-analysis-source.zip . -x '__pycache__/*' '*/__pycache__/*' '*.pyc' '.ipynb_checkpoints/*')

# Check: main.py and upstream/collect.py must be listed without a 3-analysis/ prefix
unzip -l dhcli/3-analysis-source.zip
```

Upload the archive:

```bash
dhcli upload -p "$PROJECT_NAME" artifact \
  -n 3-analysis-source -f dhcli/3-analysis-source.zip
```

Then check that the upload ran successfully with the command

```bash
dhcli get -p "$PROJECT_NAME" -o yaml artifacts -n 3-analysis-source
```

Its path on the S3 datalake can be found in the "spec > path" entry; place this path in the `SOURCE_PATH` variable, then check that it points to the zip file:

```bash
export SOURCE_PATH=$(dhcli get -p "$PROJECT_NAME" -o yaml artifacts -n 3-analysis-source | awk '/^  path:/ {print $2; exit}')

# Check: must print an s3://... path ending in .zip
echo "$SOURCE_PATH"
```

The following block validates that `PROJECT_NAME` and `SOURCE_PATH` are set and that it's run from the main repository folder, then creates a function YAML using the zipped source and the dependencies from `3-analysis/requirements.txt`. It registers the `3-analysis` function and then fetches its details. Running it again registers a new version of the function.

```bash
(
set -e
: "${PROJECT_NAME:?PROJECT_NAME is not set}"
: "${SOURCE_PATH:?SOURCE_PATH is not set}"
case "$SOURCE_PATH" in
  s3://*.zip) ;;
  *) echo "SOURCE_PATH does not look like an s3://...zip path: $SOURCE_PATH" >&2; exit 1 ;;
esac
if [ ! -r 3-analysis/requirements.txt ]; then
  echo "3-analysis/requirements.txt not found: run this from the main repository folder" >&2
  exit 1
fi
mkdir -p dhcli

cat > dhcli/3-analysis.yaml <<YAML
kind: python
name: 3-analysis
project: "$PROJECT_NAME"
spec:
  python_version: PYTHON3_11
  source:
    lang: python
    source: "zip+$SOURCE_PATH"
    handler: main:collect_results
  requirements:
YAML

while IFS= read -r requirement || [ -n "$requirement" ]; do
  requirement="${requirement%$'\r'}"
  case "$requirement" in
    ''|\#*) continue ;;
  esac
  printf '    - "%s"\n' "$requirement" >> dhcli/3-analysis.yaml
done < 3-analysis/requirements.txt

dhcli create -p "$PROJECT_NAME" functions -f dhcli/3-analysis.yaml
dhcli get -p "$PROJECT_NAME" functions -n 3-analysis
)
```

### All the runs

Check that the function is correctly registered on the platform with

```bash
dhcli get -p "$PROJECT_NAME" functions -n 3-analysis
```

To store the ID of the latest version of the function in a variable (needed by the build and the job), run the following command:

```bash
export FUNCTION_ID=$(dhcli get -p "$PROJECT_NAME" functions -n 3-analysis | awk '/^ID:/ {print $2}')

# Check: must print a non-empty ID
echo "$FUNCTION_ID"
```

## Function building

Create a YAML file in the path `dhcli/3-analysis-build.yaml` with the build instructions and resources. The `instructions` install `git`, needed by the `trident @ git+https://...` line of `3-analysis/requirements.txt`, and the OpenSlide and OpenCV system libraries that TRIDENT loads when it is imported:

```bash
cat > dhcli/3-analysis-build.yaml <<'YAML'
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
  -f dhcli/3-analysis-build.yaml python+build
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

The following block refuses to submit the job when any of the values it needs is empty, then writes `dhcli/3-analysis-job.yaml` and launches the job. `top_k` is the number of best runs listed in the report. The job runs on CPU only, so it needs no GPU profile.

```bash
(
set -e
for variable in PROJECT_NAME FUNCTION_ID TRAINING_RESULTS_KEY; do
  if [ -z "${!variable}" ]; then
    echo "$variable is not set" >&2
    exit 1
  fi
done
mkdir -p dhcli

cat > dhcli/3-analysis-job.yaml <<YAML
spec:
  inputs:
    training_results: "$TRAINING_RESULTS_KEY"
  parameters:
    output_artifact_name: 3-collection
    top_k: 10
  resources:
    cpu: "2"
    mem: "8Gi"
    disk: "20Gi"
YAML

dhcli run -p "$PROJECT_NAME" -i "$FUNCTION_ID" \
  -f dhcli/3-analysis-job.yaml python+job
)
```

Check the run state and follow the run's logs using its ID (taken from the list, kind `python+job:run`):

```bash
dhcli list -p "$PROJECT_NAME" runs
dhcli log -p "$PROJECT_NAME" -f "<run-id>"
```

When the job is `COMPLETED`, the report is available as the `3-collection` artifact:

```bash
dhcli get -p "$PROJECT_NAME" artifacts -n 3-collection
```

The artifact contains the full report folder, including `final_report.md`, and `digitalhub_inputs.json` with the key of the input artifact and the settings used.

## Resuming in a new terminal

The variables set above only live in the terminal where they were created. To resume in a new terminal (for example to launch the job after a long build), from the main repository folder:

1. `export PROJECT_NAME='<project_name>'`
2. re-run the artifact-name and key-export blocks in [Input artifact](#input-artifact) (or re-export the specific key you chose)
3. re-run the `FUNCTION_ID` export in [Function declaration > All the runs](#all-the-runs)

There is no need to upload the source, register the function or build it again.
