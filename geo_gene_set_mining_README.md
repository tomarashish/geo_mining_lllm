# GEO Gene Set Mining with LangChain

This Python script uses LangChain to automatically mine human and mouse gene sets from the Gene Expression Omnibus (GEO) database. It provides functionality to query GEO for relevant datasets, extract gene expression data, process and analyze gene sets, and save the results in various formats.

## Features

- Search GEO for datasets matching specific criteria
- Extract gene expression data for human and mouse samples
- Process and analyze gene sets using LangChain and LLMs
- Find common genes across datasets
- Generate insights about biological pathways and functions
- Save gene sets in JSON or CSV format

## Requirements

To use this script, you'll need the following Python packages:

```
langchain-openai>=0.1.0
langchain-core>=0.1.0
langchain-experimental>=0.0.47
pandas>=1.3.0
numpy>=1.20.0
requests>=2.25.0
python-dotenv>=1.0.0
pydantic>=1.8.0
```

You can install these dependencies using pip:

```bash
pip install -r requirements.txt
```

## Environment Setup

Create a `.env` file in the same directory as the script with the following variables:

```
API_KEY=your_openai_or_azure_api_key
AZURE_ENDPOINT=your_azure_endpoint  # Only needed if using Azure OpenAI
```

## Usage

### Basic Example

```python
from geo_gene_set_mining import GEOGeneSetMiner

# Initialize the miner
miner = GEOGeneSetMiner(
    llm_provider="azure",  # or "openai"
    model_name="o3-mini-gs",  # or any other model
    temperature=0.1
)

# Search for datasets related to a specific condition
datasets = miner.search_geo_datasets(
    query="breast cancer",
    max_results=5,
    min_samples=10
)

# Print the found datasets
print("\nFound Datasets:")
for ds in datasets:
    print(f"{ds.geo_accession}: {ds.title} ({ds.sample_count} samples)")
    print(f"  Organisms: {', '.join(ds.organism)}")
    print(f"  Has human samples: {ds.has_human_samples}")
    print(f"  Has mouse samples: {ds.has_mouse_samples}")

# Fetch gene expression data for human samples
human_datasets = [ds for ds in datasets if ds.has_human_samples]
if human_datasets:
    first_human_dataset = human_datasets[0]
    human_gene_set = miner.fetch_gene_expression_data(
        geo_accession=first_human_dataset.geo_accession,
        organism="human"
    )
    
    if human_gene_set:
        print(f"Found {len(human_gene_set.gene_symbols)} human genes")
        print(f"Sample genes: {', '.join(human_gene_set.gene_symbols[:10])}")

# Analyze the gene sets
if miner.gene_sets:
    analysis = miner.analyze_gene_sets()
    print("\nAnalysis Results:")
    print(f"Total gene sets: {analysis['total_gene_sets']}")
    print(f"Human gene sets: {analysis['human_gene_sets']}")
    print(f"Mouse gene sets: {analysis['mouse_gene_sets']}")

# Save the gene sets
if miner.gene_sets:
    miner.save_gene_sets("geo_gene_sets.json", format="json")
    miner.save_gene_sets("geo_gene_sets.csv", format="csv")
```

### Advanced Usage

#### Filtering by Organism

```python
# Search for mouse-specific datasets
mouse_datasets = miner.search_geo_datasets(
    query="diabetes",
    max_results=10,
    organism="Mus musculus",
    min_samples=5
)
```

#### Loading Previously Saved Gene Sets

```python
# Load gene sets from a file
miner.load_gene_sets("geo_gene_sets.json")

# Analyze the loaded gene sets
analysis = miner.analyze_gene_sets()
```

## How It Works

1. **GEO Dataset Search**: The script uses the NCBI E-utilities API to search for GEO datasets matching specific criteria.

2. **Gene Expression Data Extraction**: For each dataset, the script fetches the full dataset information and extracts gene expression data.

3. **LLM-Based Processing**: LangChain and LLMs are used to extract gene symbols and expression values from the dataset content.

4. **Fallback Mechanism**: If LLM-based extraction fails, the script falls back to regex-based extraction.

5. **Gene Set Analysis**: The script analyzes gene sets to find common genes across datasets and uses LLMs to provide insights about biological pathways and functions.

6. **Result Storage**: Gene sets can be saved in JSON or CSV format for further analysis.

## Limitations

- The script may not extract all gene expression data from complex GEO datasets.
- LLM-based extraction is limited by token limits and may not process very large datasets completely.
- The regex-based fallback extraction is a simple approach and may include non-gene symbols.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
