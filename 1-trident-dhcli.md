# 1 - Colorectal fm local validation

## Preliminary operations

All the commands below must be run from the main repository folder, in the same terminal session: several steps store values in shell variables that later steps reuse (see [Resuming in a new terminal](#resuming-in-a-new-terminal)).

Open the main repository folder in the terminal and check that you are in the right place:

```bash
# Must print the step folder and its requirements file
ls -d 1-trident 1-trident/requirements.txt 1-trident/main.py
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

Create the project and check the success of the operation; to do so, it's convenient to create a variable containing the project name that can be also used by other commands (remember to place the actual name in place of `<project_name>`).

```bash
# Creates a variable with the chosen project name
export PROJECT_NAME='<project_name>'

# Creates the project with the specified name (fails harmlessly if it already exists)
dhcli create projects -n "$PROJECT_NAME"

# Checks if the project exists
dhcli get projects "$PROJECT_NAME"
```

## Hugging Face credentials

CONCH v1.5 is gated. First request access at https://huggingface.co/MahmoodLab/conchv1_5, then go to the Core utility > sidebar > Operations > Secrets > create a new one with these parameters:

* provider: kubernetes
* name: `HF_TOKEN`
* value: `<the_actual_value>` (a Hugging Face read token of the account that was granted access)

This only needs to be done once per project.

## Upload or log the artifacts

### Only for the first run

A file that is ready to be used, in the Digitalhub terminology, is an artifact. After it's been created, it can be found in the "Artifacts" section of the Core management UI.

If these input files are already registered and you want to reuse them, skip the creation and go to the section "All the runs". Running the creation again does not fail, but it adds a new version of each artifact.

First create a function that writes a YAML file and registers it on the platform:

```bash
create_existing_artifact() {
  artifact_name="$1"
  artifact_path="$2"
  artifact_yaml="dhcli/${artifact_name}.yaml"

  : "${PROJECT_NAME:?PROJECT_NAME is not set}"
  mkdir -p dhcli

  cat > "$artifact_yaml" <<YAML
kind: artifact
name: "$artifact_name"
project: "$PROJECT_NAME"
spec:
  path: "$artifact_path"
YAML

  dhcli create -p "$PROJECT_NAME" -f "$artifact_yaml" artifacts
}
```

Then use this function for every artifact:

```bash
# CRS1 label files
create_existing_artifact crs1_labels \
  's3://dsh-datalake/colorectal-fm-1/IMP-CRS2024-Dataset/CRS1/labels.csv'

# CRS2 label files
create_existing_artifact crs2_labels \
  's3://dsh-datalake/colorectal-fm-1/IMP-CRS2024-Dataset/CRS2/labels.csv'

# CRSTest label files
create_existing_artifact crst_labels \
  's3://dsh-datalake/colorectal-fm-1/IMP-CRS2024-Dataset/CRS_Test/labels.csv'

# CRS1 slides files
create_existing_artifact crs1_slides \
  's3://dsh-datalake/colorectal-fm-1/IMP-CRS2024-Dataset/CRS1/slides/'

# CRS2 slides files
create_existing_artifact crs2_slides \
  's3://dsh-datalake/colorectal-fm-1/IMP-CRS2024-Dataset/CRS2/slides/'

# CRSTest slides files
create_existing_artifact crst_slides \
  's3://dsh-datalake/colorectal-fm-1/IMP-CRS2024-Dataset/CRS_Test/slides/'
```

### All the runs

To get a list of all the versions of an artifact, execute `dhcli list -p "$PROJECT_NAME" artifacts -n <artifact_name>`

```bash
# CRS1 label files
dhcli list -p "$PROJECT_NAME" artifacts -n crs1_labels

# CRS2 label files
dhcli list -p "$PROJECT_NAME" artifacts -n crs2_labels

# CRSTest label files
dhcli list -p "$PROJECT_NAME" artifacts -n crst_labels

# CRS1 slides files
dhcli list -p "$PROJECT_NAME" artifacts -n crs1_slides

# CRS2 slides files
dhcli list -p "$PROJECT_NAME" artifacts -n crs2_slides

# CRSTest slides files
dhcli list -p "$PROJECT_NAME" artifacts -n crst_slides
```

Running `dhcli get -p "$PROJECT_NAME" artifacts -n <artifact_name>` gets the latest version, while `dhcli get -p "$PROJECT_NAME" artifacts <artifact_ID>` gets the specified version.

```bash
# Retrieve an artifact
dhcli get -p "$PROJECT_NAME" artifacts -n <artifact_name>
```

To assign the key of the latest version of each artifact to a variable (it will be needed to launch the jobs), run these commands. The last line prints every key so you can check that none of them is empty:

```bash
# CRS1 labels files
export CRS1_LABELS_KEY=$(dhcli get -p "$PROJECT_NAME" artifacts -n crs1_labels | awk '/^Key:/ {print $2}')

# CRS2 labels files
export CRS2_LABELS_KEY=$(dhcli get -p "$PROJECT_NAME" artifacts -n crs2_labels | awk '/^Key:/ {print $2}')

# CRSTest labels files
export CRST_LABELS_KEY=$(dhcli get -p "$PROJECT_NAME" artifacts -n crst_labels | awk '/^Key:/ {print $2}')

# CRS1 slides files
export CRS1_SLIDES_KEY=$(dhcli get -p "$PROJECT_NAME" artifacts -n crs1_slides | awk '/^Key:/ {print $2}')

# CRS2 slides files
export CRS2_SLIDES_KEY=$(dhcli get -p "$PROJECT_NAME" artifacts -n crs2_slides | awk '/^Key:/ {print $2}')

# CRSTest slides files
export CRST_SLIDES_KEY=$(dhcli get -p "$PROJECT_NAME" artifacts -n crst_slides | awk '/^Key:/ {print $2}')

# Check: every line must show a store://... key
env | grep -E '^CRS[12T]_(LABELS|SLIDES)_KEY='
```

## Function declaration

### First run or source changes

The function source is uploaded to the platform as a zip archive. Create it (again) on the first run and every time the code in `1-trident/` changes.

The archive must contain the **contents** of `1-trident/` at its root (`main.py`, `run_batch_of_slides.py`, `requirements.txt`, ...), not the `1-trident/` folder itself: the handler `main:trident_feature_extraction` is looked up as `main.py` at the root of the extracted archive. From the main repository folder run:

```bash
rm -f dhcli/1-trident-source.zip
(cd 1-trident && zip -r ../dhcli/1-trident-source.zip . -x '__pycache__/*' '*.pyc' '.ipynb_checkpoints/*')

# Check: main.py must be listed without any folder prefix
unzip -l dhcli/1-trident-source.zip
```

To declare the function and make it usable on the platform, the archive first needs to be uploaded. Do it with

```bash
# Upload the zip
dhcli upload -p "$PROJECT_NAME" artifact \
  -n 1-trident-source -f dhcli/1-trident-source.zip
```

Then check that the upload ran successfully with the command

```bash
dhcli get -p "$PROJECT_NAME" -o yaml artifacts -n 1-trident-source
```

Its path on the S3 datalake can be found in the "spec > path" entry; conveniently place this path in the `SOURCE_PATH` variable by running the following command, then check that it points to the zip file:

```bash
export SOURCE_PATH=$(dhcli get -p "$PROJECT_NAME" -o yaml artifacts -n 1-trident-source | awk '/^  path:/ {print $2; exit}')

# Check: must print an s3://... path ending in .zip
echo "$SOURCE_PATH"
```

The following block validates that `PROJECT_NAME` and `SOURCE_PATH` are set and that it's run from the main repository folder, then creates a function YAML using the zipped source and the dependencies from `1-trident/requirements.txt`. It registers the `1-trident` function and then fetches its details. Running it again registers a new version of the function.

```bash
(
set -e
: "${PROJECT_NAME:?PROJECT_NAME is not set}"
: "${SOURCE_PATH:?SOURCE_PATH is not set}"
case "$SOURCE_PATH" in
  s3://*.zip) ;;
  *) echo "SOURCE_PATH does not look like an s3://...zip path: $SOURCE_PATH" >&2; exit 1 ;;
esac
if [ ! -r 1-trident/requirements.txt ]; then
  echo "1-trident/requirements.txt not found: run this from the main repository folder" >&2
  exit 1
fi
mkdir -p dhcli

cat > dhcli/1-trident.yaml <<YAML
kind: python
name: 1-trident
project: "$PROJECT_NAME"
spec:
  python_version: PYTHON3_11
  source:
    lang: python
    source: "zip+$SOURCE_PATH"
    handler: main:trident_feature_extraction
  requirements:
YAML

while IFS= read -r requirement || [ -n "$requirement" ]; do
  requirement="${requirement%$'\r'}"
  case "$requirement" in
    ''|\#*) continue ;;
  esac
  printf '    - "%s"\n' "$requirement" >> dhcli/1-trident.yaml
done < 1-trident/requirements.txt

dhcli create -p "$PROJECT_NAME" functions -f dhcli/1-trident.yaml
dhcli get -p "$PROJECT_NAME" functions -n 1-trident
)
```

### All the runs

Check that the function is correctly registered on the platform with

```bash
dhcli get -p "$PROJECT_NAME" functions -n 1-trident
```

To store the ID of the latest version of the function in a variable (needed by the build and the jobs), run the following command:

```bash
export FUNCTION_ID=$(dhcli get -p "$PROJECT_NAME" functions -n 1-trident | awk '/^ID:/ {print $2}')

# Check: must print a non-empty ID
echo "$FUNCTION_ID"
```

## Function building

Create a YAML file in the path `dhcli/1-trident-build.yaml` with the build instructions and resources. The `instructions` install the system libraries TRIDENT needs (`git` for the `trident @ git+https://...` requirement, OpenSlide and OpenCV dependencies to read the slides):

```bash
cat > dhcli/1-trident-build.yaml <<'YAML'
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
  -f dhcli/1-trident-build.yaml python+build
```

`dhcli run` only prints "Created successfully." and not the ID of the run: get it from the list of runs (the most recent one, with kind `python+build:run`). Check the progress of the build until its state is `COMPLETED`, and inspect the logs if needed:

```bash
# Check until the state of the build run is COMPLETED
dhcli list -p "$PROJECT_NAME" runs

# Follow the logs of the build run
dhcli log -p "$PROJECT_NAME" -f "<build-run-id>"
```

**Do not launch the jobs until the build is `COMPLETED`.**

## Function running

Select the extraction preset and its corresponding patch and slide encoders. Change `EXTRACTION_PRESET` to `prism` or `titan` to run a different preset.

```bash
# Select here the extraction preset: conch, prism or titan
export EXTRACTION_PRESET=conch

case "$EXTRACTION_PRESET" in
  conch)
    PATCH_ENCODER=conch_v15
    SLIDE_ENCODER=null
    MAG=20
    PATCH_SIZE=512
    ;;
  prism)
    PATCH_ENCODER=virchow
    SLIDE_ENCODER=prism
    MAG=20
    PATCH_SIZE=224
    ;;
  titan)
    PATCH_ENCODER=conch_v15
    SLIDE_ENCODER=titan
    MAG=20
    PATCH_SIZE=512
    ;;
  *)
    printf 'Unknown extraction preset: %s\n' "$EXTRACTION_PRESET" >&2
    unset PATCH_ENCODER SLIDE_ENCODER MAG PATCH_SIZE
    ;;
esac

# Check the selected values
echo "patch=$PATCH_ENCODER slide=$SLIDE_ENCODER mag=$MAG patch_size=$PATCH_SIZE"
```

The corresponding feature directories in the output artifacts are:

* CONCH: `20x_512px_0px_overlap/features_conch_v15`
* PRISM: `20x_224px_0px_overlap/slide_features_prism`
* TITAN: `20x_512px_0px_overlap/slide_features_titan`

Declare this function that will be used to launch jobs. It refuses to submit a job when any of the values it needs is empty.

```bash
write_trident_job() {
  job_name="$1"
  slides_key="$2"
  labels_key="$3"
  output_name="$4"
  disk_size="$5"
  job_yaml="dhcli/1-trident-job-${job_name}.yaml"

  if [ -z "$PROJECT_NAME" ] || [ -z "$FUNCTION_ID" ] || [ -z "$PATCH_ENCODER" ] \
     || [ -z "$SLIDE_ENCODER" ] || [ -z "$MAG" ] || [ -z "$PATCH_SIZE" ]; then
    echo "PROJECT_NAME, FUNCTION_ID or the preset variables are not set" >&2
    return 1
  fi
  if [ -z "$job_name" ] || [ -z "$slides_key" ] || [ -z "$labels_key" ] \
     || [ -z "$output_name" ] || [ -z "$disk_size" ]; then
    echo "Usage: write_trident_job <job_name> <slides_key> <labels_key> <output_name> <disk_GiB> (no empty values)" >&2
    return 1
  fi
  mkdir -p dhcli

  cat > "$job_yaml" <<YAML
spec:
  inputs:
    slides: "$slides_key"
    labels: "$labels_key"
  parameters:
    output_artifact_name: "$output_name"
    task: all
    patch_encoder: "$PATCH_ENCODER"
    slide_encoder: $SLIDE_ENCODER
    mag: $MAG
    patch_size: $PATCH_SIZE
    gpus: [0]
  profile: 1xrtx6000pro
  resources:
    cpu: "8"
    mem: "32Gi"
    gpu: "1"
    disk: "${disk_size}Gi"
  secrets:
    - HF_TOKEN
YAML

  dhcli run -p "$PROJECT_NAME" -i "$FUNCTION_ID" \
    -f "$job_yaml" python+job
}
```

Create and launch a job for each cohort. CRS2 is the larger training set, so its disk request is higher; adjust disk allocations to fit the slide data.

```bash
# CRS1
write_trident_job validation "$CRS1_SLIDES_KEY" "$CRS1_LABELS_KEY" \
  1-trident-features-val 1200

# CRS2
write_trident_job train "$CRS2_SLIDES_KEY" "$CRS2_LABELS_KEY" \
  1-trident-features-train 3300

# CRSTest
write_trident_job internal-test "$CRST_SLIDES_KEY" "$CRST_LABELS_KEY" \
  1-trident-features-internal-test 1000
```

Check the run states and follow a run's logs using its ID (taken from the list, kind `python+job:run`):

```bash
dhcli list -p "$PROJECT_NAME" runs
dhcli log -p "$PROJECT_NAME" -f "<run-id>"
```

When a job is `COMPLETED`, its features are available as the artifact named by `output_artifact_name`:

```bash
dhcli get -p "$PROJECT_NAME" artifacts -n 1-trident-features-val
```

## Resuming in a new terminal

The variables set above only live in the terminal where they were created. To resume in a new terminal (for example to launch the jobs after a long build), from the main repository folder:

1. `export PROJECT_NAME='<project_name>'`
2. re-run the key-export block in [Upload or log the artifacts > All the runs](#all-the-runs)
3. re-run the `FUNCTION_ID` export in [Function declaration > All the runs](#all-the-runs-1)
4. re-run the preset block and the `write_trident_job` declaration in [Function running](#function-running)

There is no need to upload the source, register the function or build it again.
