### Extracting narratives from visual data
<img width="618" height="568" alt="traveling_narr_cop_m" scripts="https://github.com/user-attachments/assets/00ff0540-9f61-4272-a419-746f8ecf756c" />

This repo contains all the code used for interpreting images with corresponding text and extracting narratives. 
The main logic is invoked by the 'main.py' script. 


### Usage
The pipeline consists of two stages:

1. Description generation: interpret the images and corresponding text using a VLLM.
2. Narrative extraction: preprocess the generated descriptions, clusters noun phrases and verbs.
(2.1 A manual adjustment of the found noun phrase and verb clusters)
3. Narrative extraction: constructs narrative graphs. 

The description and narrative setup require separate environments because they use different versions of `transformers`.

**1. Create different virtual environments for description generation and narrative extraction**

Steps for both environments should be run separately. These instructions are for Windows.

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

For all stages, additional alterations can be made in the config.py files.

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

**2.2 Preprocessing and Clustering**

python scripts/main.py --stage cluster  --description_input_file <descriptions_input_file>

For usage with example data, use <descriptions_input_file> data/prompt_with_text_step2.tsv

| Argument                          | Description                                                                                                                    | Default             |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ------------------- |
| `--stage`                         | Pipeline stage. Use `cluster` for this stage.                                                                                  | Required            |
| `-di`, `--description_input_file` | TSV containing `Dir`, `ImageID`, and `Labels`.                                                                                 | Required            |
| `-o`, `--output-dir`              | Directory where generated files are saved.                                                                                     | `output_narratives` |
| `-n`, `--n_processes`             | Number of processes used by spaCy's `nlp.pipe()`.                                                                              | `1`                 |
|                                   | Use `1` for single-process execution or `-1` to use all available CPU cores.                                                   |                     |    

**2.3 Building Narrative Graph**

python scripts/main.py --stage narrative --input_file <input_file>

For usage with example data, use <input_file> data/data.tsv

| Argument                          | Description                                                                                                                    | Default             |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ------------------- |
| `--stage`                         | Pipeline stage. Use `narrative` for this stage.                                                                                | Required            |
| `-i`, `--input_file`              | Original input TSV containing `path`, `event`, and `usr_type`.                                                                 | Required            |
| `-o`, `--output-dir`              | Directory where generated files are saved.                                                                                     | `output_narratives` |
| `-n`, `--n_processes`             | Number of processes used by spaCy's `nlp.pipe()`.                                                                              | `1`                 |
|                                   | Use `1` for single-process execution or `-1` to use all available CPU cores.                                                   |                     |    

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



### 3. Output data

The output data is saved in the directory specified by `--output-dir` (default: `output_narratives`).

The output folder contains results of the preprocessing steps (/data), the clustering (/clustering) and the final narrative graphs (/graphs).


**3.1 Description sentences (`description_sentences.csv`)**

This file contains the sentences extracted from the generated image descriptions. Each description is split into individual sentences.

| Column | Description |
| ------ | ----------- |
| `Dir` | Directory containing the image. |
| `ImageID` | Image filename. |
| `sentence` | Extracted sentence from the image description. |


**3.2 Parsed description sentences (`description_parsed_sentences.csv`)**

This file contains the sentences after preprocessing and parsing. Each sentence is represented as a sequence of parsed labels and corresponding sentence elements.

| Column | Description |
| ------ | ----------- |
| `sentence_id` | Unique identifier of the sentence. If a sentence is split into multiple parts, each part receives its own identifier (e.g. `2_0`, `2_1`). |
| `parsed_labels` | Part-of-speech and phrase labels assigned to the sentence elements (e.g. `NP`, `VB`, `IN`). |
| `parsed_sentence` | The corresponding words or phrases in the same order as the parsed labels. |
| `Dir` | Directory containing the image. |
| `ImageID` | Image filename. |
| `sentence` | Original extracted sentence before parsing. |

**3.3 Noun phrase and verb clusters (`noun_phrases.csv` and `verbs.csv`)**

During the clustering stage, noun phrases and verbs identified in the parsed sentences are grouped into clusters. Two CSV files are generated, one for noun phrase clusters (`noun_phrases/clusters.csv`) and one for verb clusters (`verbs/clusters.csv`).

Both files contain the following columns:

| Column | Description |
| ------ | ----------- |
| `label` | Representative label assigned to the cluster. |
| `phrases` | List of noun phrases or verbs grouped into the cluster. |
| `size` | Number of phrases contained in the cluster. |

These files contain the identified clusters and their associated phrases. They can be manually adjusted before proceeding with narrative graph construction. The updated clusters are subsequently used to replace the original phrases in the processed data.

**3.4 Processed data (`processed_data.csv`)**

This file contains the final preprocessed data after clustering and merging with the original input data. It combines the parsed sentences with their associated image and post information. This file is used as input for constructing the narrative graphs.

In addition to the columns from `description_parsed_sentences.csv`, it contains:

| Column | Description |
| ------ | ----------- |
| `path` | Full path to the image, combining `Dir` and `ImageID`. |
| `day` | Day associated with the post. |
| `id` | Original post ID. |
| `media_id` | ID of the associated media item. |
| `event` | Event associated with the post. |
| `usr_type` | Type of user who posted the image. |
| `text` | Original text associated with the image. |
| `lang` | Language of the original text. |

The parsed labels and sentence elements are updated during clustering using the identified noun phrase and verb clusters.

**3.5 Narrative graph (JSON)**

The narrative graphs are saved as `.json` files. Each JSON file contains the graph structure and its associated information. Two types of JSON are specified: one including prepositional information and one including only the verb edges. Only the latter graph is vizualized in the next step. 

The graph is represented as a directed multigraph and consists of:

- `nodes`: The nodes in the graph, representing the identified entities and concepts.
- `edges`: The directed relationships between nodes, including their labels and part-of-speech information.
- `sentence_ids`: The sentence IDs in which a node or edge occurs.
- `media_ids`: The media IDs associated with a node or edge.

The JSON files can be used for further analysis or for generating ego-graphs.

**3.6 Narrative graph (HTML)**

For each narrative graph, an `.html` file is generated. This file provides an interactive visualization of the graph, allowing the user to explore the nodes and their relationships.

The HTML files can be opened in a web browser.

**3.7 Additional node information**

An additional `.csv` file is generated for each narrative graph. This file provides sentence-level information about the verb relationships in the graph, together with additional context from prepositional relationships.

Each row represents a verb relationship in a specific sentence and contains the following columns:

| Column | Description |
| ------ | ----------- |
| `Node ID` | ID of the first node in the verb relationship. |
| `First node with additional information` | First node, including any additional information from connected prepositional relationships in the same sentence. |
| `Verb label` | Label describing the verb relationship between the two nodes. |
| `Other node` | ID of the second node in the verb relationship. |
| `Second node with additional information` | Second node, including any additional information from connected prepositional relationships in the same sentence. |
| `Sentence ID` | ID of the sentence in which the relationship occurs. |

The additional information includes prepositional relationships that occur before or after a node, providing more context about the relationship expressed in the sentence. If no additional relationships hold, this field is empty.




