"""
Example script demonstrating how to use the GEO Gene Set Mining functionality.

This script shows how to:
1. Search for GEO datasets related to a specific condition
2. Extract gene sets from human and mouse samples
3. Analyze the gene sets and find common genes
4. Save the results to files
"""

from geo_gene_set_mining import GEOGeneSetMiner

def main():
    print("GEO Gene Set Mining Example")
    print("==========================\n")
    
    # Initialize the miner with Azure OpenAI
    # You can also use "openai" as the provider
    miner = GEOGeneSetMiner(
        llm_provider="azure",
        model_name="o3-mini-gs",  # Change to your preferred model
        temperature=0.1
    )
    
    # Example 1: Search for breast cancer datasets
    print("Example 1: Searching for breast cancer datasets...")
    breast_cancer_datasets = miner.search_geo_datasets(
        query="breast cancer",
        max_results=3,  # Limiting to 3 for this example
        min_samples=10
    )
    
    # Print the found datasets
    print("\nFound Breast Cancer Datasets:")
    for ds in breast_cancer_datasets:
        print(f"{ds.geo_accession}: {ds.title} ({ds.sample_count} samples)")
        print(f"  Organisms: {', '.join(ds.organism)}")
        print(f"  Has human samples: {ds.has_human_samples}")
        print(f"  Has mouse samples: {ds.has_mouse_samples}")
    
    # Example 2: Search for mouse-specific diabetes datasets
    print("\nExample 2: Searching for mouse diabetes datasets...")
    mouse_diabetes_datasets = miner.search_geo_datasets(
        query="diabetes",
        max_results=3,  # Limiting to 3 for this example
        organism="Mus musculus",
        min_samples=5
    )
    
    # Print the found datasets
    print("\nFound Mouse Diabetes Datasets:")
    for ds in mouse_diabetes_datasets:
        print(f"{ds.geo_accession}: {ds.title} ({ds.sample_count} samples)")
        print(f"  Organisms: {', '.join(ds.organism)}")
    
    # Example 3: Fetch gene expression data for a human breast cancer dataset
    human_datasets = [ds for ds in breast_cancer_datasets if ds.has_human_samples]
    if human_datasets:
        first_human_dataset = human_datasets[0]
        print(f"\nExample 3: Fetching human gene data for {first_human_dataset.geo_accession}...")
        human_gene_set = miner.fetch_gene_expression_data(
            geo_accession=first_human_dataset.geo_accession,
            organism="human"
        )
        
        if human_gene_set:
            print(f"Found {len(human_gene_set.gene_symbols)} human genes")
            print(f"Sample genes: {', '.join(human_gene_set.gene_symbols[:10])}")
    
    # Example 4: Fetch gene expression data for a mouse diabetes dataset
    if mouse_diabetes_datasets:
        first_mouse_dataset = mouse_diabetes_datasets[0]
        print(f"\nExample 4: Fetching mouse gene data for {first_mouse_dataset.geo_accession}...")
        mouse_gene_set = miner.fetch_gene_expression_data(
            geo_accession=first_mouse_dataset.geo_accession,
            organism="mouse"
        )
        
        if mouse_gene_set:
            print(f"Found {len(mouse_gene_set.gene_symbols)} mouse genes")
            print(f"Sample genes: {', '.join(mouse_gene_set.gene_symbols[:10])}")
    
    # Example 5: Analyze the gene sets
    if miner.gene_sets:
        print("\nExample 5: Analyzing gene sets...")
        analysis = miner.analyze_gene_sets()
        
        print("\nAnalysis Results:")
        print(f"Total gene sets: {analysis['total_gene_sets']}")
        print(f"Human gene sets: {analysis['human_gene_sets']}")
        print(f"Mouse gene sets: {analysis['mouse_gene_sets']}")
        print(f"Unique human genes: {analysis['unique_human_genes']}")
        print(f"Unique mouse genes: {analysis['unique_mouse_genes']}")
        
        if 'common_human_genes' in analysis and analysis['common_human_genes']:
            print(f"\nCommon human genes: {', '.join(analysis['common_human_genes'][:10])}")
        
        if 'common_mouse_genes' in analysis and analysis['common_mouse_genes']:
            print(f"\nCommon mouse genes: {', '.join(analysis['common_mouse_genes'][:10])}")
        
        if 'llm_analysis' in analysis and 'summary' in analysis['llm_analysis']:
            print("\nLLM Analysis:")
            print(analysis['llm_analysis']['summary'])
    
    # Example 6: Save the gene sets
    if miner.gene_sets:
        print("\nExample 6: Saving gene sets...")
        miner.save_gene_sets("example_gene_sets.json", format="json")
        miner.save_gene_sets("example_gene_sets.csv", format="csv")
        print("Gene sets saved to example_gene_sets.json and example_gene_sets.csv")

if __name__ == "__main__":
    main()
