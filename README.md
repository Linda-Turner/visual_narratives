### Extracting narratives from visual data
<img width="618" height="568" alt="traveling_narr_cop_m" scripts="https://github.com/user-attachments/assets/00ff0540-9f61-4272-a419-746f8ecf756c" />

This repo contains all the code used for interpreting images with corresponding text and extracting narratives. 
The main logic is invoked by the 'main.py' script. 


### Usage
The pipeline consists of two stages:

1. Description generation: interpret the images and corresponding text using a VLLM.
2. Narrative extraction: preprocess the generated descriptions, clusters noun phrases and verbs, and constructs narrative graphs.

The two stages require separate environments because they use different versions of `transformers`.

**1. Create different virtual environments for description generation and narrative extraction**

Steps for both environments should be run separately

**1.1 Create the virtual environments with Python 3.12**

python3.12 -m venv .visnarr_descriptions

or

python3.12 -m venv .visnarr_narratives

**1.2 Activate it**

source .visnarr_descriptions/bin/activate

or

source .visnarr_narratives/bin/activate

**1.3 Install all packages with pip in the same venv**

python -m pip install -r requirements_description.txt

or

python -m pip install -r requirements_narrative.txt

**1.4 Install spacy model**

python -m spacy download en_core_web_sm

**2. Run code**

Depending on the stage different arguments should be passed.

**2.1 Description generation**

python scripts/main.py --stage description --input_file <input_file>

For usage with example data, use <input_file> is data/data.tsv 

| Argument              | Description                                                    | Default             |
| --------------------- | -------------------------------------------------------------- | ------------------- |
| `--stage`             | Pipeline stage. Use `descriptions` for this stage.             | Required            |
| `-i`, `--input_file`  | Input TSV containing image paths and post information.         | Required            |
| `-o`, `--output-dir`  | Directory where generated files are saved.                     | `output_narratives` |
| `-m`, `--model`       | Vision-language model to use. Currently `gemma` or `gpt`.      | `gemma`             |
| `-p1`, `--prompt1`    | Prompt used for the first description step.                    | `''`                |
|                       | Can also be changed in scripts\generate_description\config.py      |                     |
| `-p2`, `--prompt2`    | Prompt used for the second description step.                   | `''`                |
|                       | Can also be changed in scripts\generate_description\config.py      |                     |
| `-c`, `--credentials` | File containing OpenAI credentials when using GPT.             | `openai_api.txt`    |
| `-t`, `--max_tokens`  | Maximum number of tokens generated in the descriptions.        | `2000`              |

**2.2 Narrative extraction**

python scripts/main.py --stage narrative --input_file <input_file> --description_input_file <descriptions_input_file>

For usage with example data, use <input_file> data/data.tsv and <descriptions_input_file> data/prompt_with_text_step2.tsv

| Argument                          | Description                                                                                                                    | Default             |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ------------------- |
| `--stage`                         | Pipeline stage. Use `narrative` for this stage.                                                                                | Required            |
| `-i`, `--input_file`              | Original input TSV containing `path`, `event`, and `usr_type`.                                                                 | Required            |
| `-di`, `--description_input_file` | TSV containing `Dir`, `ImageID`, and `Labels`.                                                                                 | Required            |
| `-o`, `--output-dir`              | Directory where generated files are saved.                                                                                     | `output_narratives` |
| `-n`, `--n_processes`             | Number of processes used by spaCy's `nlp.pipe()`.                                                                              | `1`                 |
|                                   | Use `1` for single-process execution or `-1` to use all available CPU cores.                                                   |                     |    

For both stages, additional alterations can be made in the config.py files.

If the code is run with the example data, narrative graphs are created for two global events: the Global Week for Future Climate Strikes, and the yearly United Nations Framework Convention on Climate Change COP conference. These global events are framed through different users: the movement and the countermovement.

The user can use the created graphs to generate ego-graphs. 

### Input data
The input data is provided as a .tsv file.

The <input_file> must contain at least the following columns:

| Column     | Description                                                                               |
| ---------- | ----------------------------------------------------------------------------------------- |
| `path`     | Path to the image file from the associated directory                                      |
| `text`     | Text associated with the image                                                            |
| `event`    | Specific issue or event in happening around a topic (here climate strike and conference)  |
| `usr_type` | Type of user who posted the image (here movement and countermovement)                     |

The `event` and `usr_type` values are retained throughout the pipeline and are used when constructing the narrative graphs.

The <description_input_file> must contain at least the following columns:

| Column    | Description                        |
| --------- | ---------------------------------- |
| `Dir`     | Directory containing the image     |
| `ImageID` | Image filename                     |
| `Labels`  | Generated description of the image |




