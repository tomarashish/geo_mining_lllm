"""
GEO Gene Set Mining with LangChain

This script uses LangChain to automatically mine human and mouse gene sets from the
Gene Expression Omnibus (GEO) database. It provides functionality to:
1. Query GEO for relevant datasets
2. Extract gene expression data for human and mouse samples
3. Process and analyze the gene sets
4. Save the results in various formats
"""

import os
import json
import pandas as pd
import numpy as np
import requests
import re
import time
from typing import List, Dict, Any, Optional, Union, Tuple
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from io import StringIO

# LangChain imports
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.pydantic_v1 import BaseModel as LCBaseModel
from langchain_core.runnables import RunnablePassthrough

# Load environment variables
load_dotenv()

class GEODataset(BaseModel):
    """Model for GEO dataset information"""
    geo_accession: str = Field(description="GEO accession number (e.g., GSE12345)")
    title: str = Field(description="Dataset title")
    organism: List[str] = Field(description="List of organisms in the dataset")
    platform: str = Field(description="Platform used for the experiment")
    sample_count: int = Field(description="Number of samples in the dataset")
    has_human_samples: bool = Field(description="Whether the dataset contains human samples")
    has_mouse_samples: bool = Field(description="Whether the dataset contains mouse samples")

class GeneSet(BaseModel):
    """Model for gene set information"""
    geo_accession: str = Field(description="GEO accession number")
    organism: str = Field(description="Organism (human or mouse)")
    gene_symbols: List[str] = Field(description="List of gene symbols")
    expression_values: Optional[Dict[str, List[float]]] = Field(description="Expression values by sample", default=None)
    metadata: Dict[str, Any] = Field(description="Additional metadata", default_factory=dict)

class GEOGeneSetMiner:
    """
    A class for mining gene sets from the Gene Expression Omnibus (GEO) database
    using LangChain for processing and analysis.
    """
    
    def __init__(
        self,
        llm_provider: str = "azure",
        model_name: str = "o3-mini-gs",
        temperature: float = 0.0,
        api_key: Optional[str] = None,
        azure_endpoint: Optional[str] = None,
        api_version: str = "2024-10-21"
    ):
        """
        Initialize the GEO gene set miner.
        
        Args:
            llm_provider: The LLM provider to use ('azure' or 'openai')
            model_name: The name of the model to use
            temperature: The temperature parameter for the LLM
            api_key: The API key for the LLM provider (defaults to API_KEY env var)
            azure_endpoint: The Azure endpoint URL (required if llm_provider is 'azure')
            api_version: The API version to use for Azure OpenAI
        """
        self.llm_provider = llm_provider
        self.model_name = model_name
        self.temperature = temperature
        self.api_key = api_key or os.getenv('API_KEY')
        self.azure_endpoint = azure_endpoint or os.getenv('AZURE_ENDPOINT') or "https://api.nlp.dev.uptimize.merckgroup.com"
        self.api_version = api_version
        
        # Initialize the LLM
        self._init_llm()
        
        # Base URLs for GEO API
        self.geo_base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
        self.geo_query_url = f"{self.geo_base_url}esearch.fcgi"
        self.geo_summary_url = f"{self.geo_base_url}esummary.fcgi"
        self.geo_fetch_url = f"{self.geo_base_url}efetch.fcgi"
        
        # Initialize storage for results
        self.datasets = []
        self.gene_sets = []
    
    def _init_llm(self):
        """Initialize the LLM based on the provider."""
        if self.llm_provider.lower() == "azure":
            self.llm = AzureChatOpenAI(
                model_name=self.model_name,
                azure_endpoint=self.azure_endpoint,
                api_version=self.api_version,
                temperature=self.temperature,
                openai_api_key=self.api_key
            )
        elif self.llm_provider.lower() == "openai":
            self.llm = ChatOpenAI(
                model_name=self.model_name,
                temperature=self.temperature,
                openai_api_key=self.api_key
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")
    
    def search_geo_datasets(
        self, 
        query: str, 
        max_results: int = 20, 
        organism: Optional[str] = None,
        min_samples: int = 0
    ) -> List[GEODataset]:
        """
        Search for GEO datasets matching the query.
        
        Args:
            query: The search query
            max_results: Maximum number of results to return
            organism: Filter by organism (e.g., 'Homo sapiens', 'Mus musculus')
            min_samples: Minimum number of samples required
            
        Returns:
            A list of GEODataset objects
        """
        print(f"Searching GEO for: {query}")
        
        # Build the search query
        search_query = f"{query} AND gse[Entry Type]"
        if organism:
            search_query += f" AND {organism}[Organism]"
        
        # Search for datasets
        params = {
            "db": "gds",
            "term": search_query,
            "retmax": max_results,
            "retmode": "json",
            "sort": "relevance"
        }
        
        response = requests.get(self.geo_query_url, params=params)
        if response.status_code != 200:
            raise Exception(f"Error searching GEO: {response.status_code}")
        
        search_result = response.json()
        id_list = search_result.get("esearchresult", {}).get("idlist", [])
        
        if not id_list:
            print("No datasets found matching the query.")
            return []
        
        # Get summaries for the datasets
        params = {
            "db": "gds",
            "id": ",".join(id_list),
            "retmode": "json"
        }
        
        response = requests.get(self.geo_summary_url, params=params)
        if response.status_code != 200:
            raise Exception(f"Error fetching dataset summaries: {response.status_code}")
        
        summary_result = response.json()
        summaries = summary_result.get("result", {})
        
        # Process the summaries
        datasets = []
        for id_key in id_list:
            if id_key in summaries:
                summary = summaries[id_key]
                
                # Extract GEO accession
                geo_accession = summary.get("accession", "")
                if not geo_accession.startswith("GSE"):
                    continue
                
                # Extract organisms
                organisms = []
                for item in summary.get("organism", []):
                    if isinstance(item, str):
                        organisms.append(item)
                
                # Check if dataset has human or mouse samples
                has_human = any("Homo sapiens" in org for org in organisms)
                has_mouse = any("Mus musculus" in org for org in organisms)
                
                # Extract sample count
                sample_count = int(summary.get("samples", "0"))
                
                # Skip if doesn't meet minimum sample requirement
                if sample_count < min_samples:
                    continue
                
                # Create dataset object
                dataset = GEODataset(
                    geo_accession=geo_accession,
                    title=summary.get("title", ""),
                    organism=organisms,
                    platform=summary.get("platform", ""),
                    sample_count=sample_count,
                    has_human_samples=has_human,
                    has_mouse_samples=has_mouse
                )
                
                datasets.append(dataset)
        
        self.datasets = datasets
        print(f"Found {len(datasets)} datasets matching the criteria.")
        return datasets
    
    def fetch_gene_expression_data(
        self, 
        geo_accession: str, 
        organism: str = "human"
    ) -> Optional[GeneSet]:
        """
        Fetch gene expression data for a specific GEO dataset and organism.
        
        Args:
            geo_accession: The GEO accession number (e.g., GSE12345)
            organism: The organism to fetch data for ('human' or 'mouse')
            
        Returns:
            A GeneSet object or None if data couldn't be fetched
        """
        print(f"Fetching gene expression data for {geo_accession} ({organism})...")
        
        # Map organism to scientific name
        organism_map = {
            "human": "Homo sapiens",
            "mouse": "Mus musculus"
        }
        scientific_name = organism_map.get(organism.lower())
        if not scientific_name:
            raise ValueError(f"Unsupported organism: {organism}. Use 'human' or 'mouse'.")
        
        # Fetch the dataset information
        params = {
            "db": "gds",
            "id": geo_accession,
            "retmode": "text",
            "rettype": "full"
        }
        
        try:
            response = requests.get(self.geo_fetch_url, params=params)
            if response.status_code != 200:
                print(f"Error fetching dataset: {response.status_code}")
                return None
            
            # Parse the response to extract gene expression data
            content = response.text
            
            # Use LangChain to extract gene symbols and expression values
            gene_set = self._extract_gene_data_with_llm(content, geo_accession, organism)
            
            if gene_set:
                self.gene_sets.append(gene_set)
                return gene_set
            
            return None
            
        except Exception as e:
            print(f"Error fetching gene expression data: {str(e)}")
            return None
    
    def _extract_gene_data_with_llm(
        self, 
        content: str, 
        geo_accession: str, 
        organism: str
    ) -> Optional[GeneSet]:
        """
        Use LangChain to extract gene data from GEO dataset content.
        
        Args:
            content: The dataset content
            geo_accession: The GEO accession number
            organism: The organism ('human' or 'mouse')
            
        Returns:
            A GeneSet object or None if extraction failed
        """
        # Create a prompt template for extracting gene data
        prompt_template = PromptTemplate(
            template="""
            You are an expert bioinformatician tasked with extracting gene expression data from GEO datasets.
            
            Below is the content of a GEO dataset. Please extract the following information:
            1. Gene symbols (official gene symbols, not probe IDs)
            2. If available, expression values for each gene
            
            Focus only on genes from {organism} (scientific name: {scientific_name}).
            If the dataset doesn't contain gene expression data for {organism}, return an empty list.
            
            Dataset content:
            {content}
            
            Return the results in a structured format with gene symbols and expression values if available.
            """,
            input_variables=["content", "organism", "scientific_name"]
        )
        
        # Set up the output parser
        parser = PydanticOutputParser(pydantic_object=GeneSet)
        
        # Map organism to scientific name
        organism_map = {
            "human": "Homo sapiens",
            "mouse": "Mus musculus"
        }
        scientific_name = organism_map.get(organism.lower())
        
        # Create a chain to process the content
        chain = (
            {"content": lambda x: x[:10000], "organism": lambda x: x, "scientific_name": lambda x: x}
            | prompt_template
            | self.llm
            | parser
        )
        
        try:
            # Process a sample of the content (first 10000 chars to avoid token limits)
            result = chain.invoke({
                "content": content[:10000],
                "organism": organism,
                "scientific_name": scientific_name
            })
            
            # Create a gene set object
            gene_set = GeneSet(
                geo_accession=geo_accession,
                organism=organism,
                gene_symbols=result.gene_symbols if hasattr(result, "gene_symbols") else [],
                expression_values=result.expression_values if hasattr(result, "expression_values") else None,
                metadata={"extraction_method": "llm"}
            )
            
            return gene_set
            
        except Exception as e:
            print(f"Error extracting gene data with LLM: {str(e)}")
            
            # Fallback to regex-based extraction
            return self._extract_gene_data_with_regex(content, geo_accession, organism)
    
    def _extract_gene_data_with_regex(
        self, 
        content: str, 
        geo_accession: str, 
        organism: str
    ) -> GeneSet:
        """
        Use regex to extract gene data from GEO dataset content.
        
        Args:
            content: The dataset content
            geo_accession: The GEO accession number
            organism: The organism ('human' or 'mouse')
            
        Returns:
            A GeneSet object
        """
        # Simple regex patterns to find gene symbols
        human_gene_pattern = r'\b[A-Z][A-Z0-9]+\b'  # Simple pattern for human gene symbols
        mouse_gene_pattern = r'\b[A-Z][a-z0-9]+\b'  # Simple pattern for mouse gene symbols
        
        pattern = human_gene_pattern if organism.lower() == "human" else mouse_gene_pattern
        
        # Find potential gene symbols
        potential_genes = set(re.findall(pattern, content))
        
        # Filter out common words and non-gene symbols (this is a simple approach)
        common_words = {"DNA", "RNA", "PCR", "THE", "AND", "FOR", "GEO", "GSE"}
        filtered_genes = [gene for gene in potential_genes if gene not in common_words and len(gene) >= 2]
        
        # Limit to 1000 genes to avoid overwhelming results
        filtered_genes = filtered_genes[:1000]
        
        # Create a gene set object
        gene_set = GeneSet(
            geo_accession=geo_accession,
            organism=organism,
            gene_symbols=filtered_genes,
            metadata={"extraction_method": "regex"}
        )
        
        return gene_set
    
    def analyze_gene_sets(self, gene_sets: Optional[List[GeneSet]] = None) -> Dict[str, Any]:
        """
        Analyze gene sets to find common genes and patterns.
        
        Args:
            gene_sets: List of gene sets to analyze (uses self.gene_sets if None)
            
        Returns:
            Dictionary with analysis results
        """
        if gene_sets is None:
            gene_sets = self.gene_sets
        
        if not gene_sets:
            return {"error": "No gene sets available for analysis"}
        
        # Separate human and mouse gene sets
        human_sets = [gs for gs in gene_sets if gs.organism.lower() == "human"]
        mouse_sets = [gs for gs in gene_sets if gs.organism.lower() == "mouse"]
        
        # Get all unique genes
        all_human_genes = set()
        for gs in human_sets:
            all_human_genes.update(gs.gene_symbols)
        
        all_mouse_genes = set()
        for gs in mouse_sets:
            all_mouse_genes.update(gs.gene_symbols)
        
        # Find common genes across datasets
        common_human_genes = self._find_common_genes(human_sets)
        common_mouse_genes = self._find_common_genes(mouse_sets)
        
        # Use LLM to analyze the gene sets
        analysis = self._analyze_with_llm(human_sets, mouse_sets, common_human_genes, common_mouse_genes)
        
        # Compile results
        results = {
            "total_gene_sets": len(gene_sets),
            "human_gene_sets": len(human_sets),
            "mouse_gene_sets": len(mouse_sets),
            "unique_human_genes": len(all_human_genes),
            "unique_mouse_genes": len(all_mouse_genes),
            "common_human_genes": common_human_genes[:100],  # Limit to top 100
            "common_mouse_genes": common_mouse_genes[:100],  # Limit to top 100
            "llm_analysis": analysis
        }
        
        return results
    
    def _find_common_genes(self, gene_sets: List[GeneSet]) -> List[str]:
        """
        Find genes that appear in multiple gene sets.
        
        Args:
            gene_sets: List of gene sets to analyze
            
        Returns:
            List of common genes sorted by frequency
        """
        if not gene_sets:
            return []
        
        # Count gene occurrences
        gene_counts = {}
        for gs in gene_sets:
            for gene in gs.gene_symbols:
                if gene in gene_counts:
                    gene_counts[gene] += 1
                else:
                    gene_counts[gene] = 1
        
        # Sort by frequency
        sorted_genes = sorted(gene_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Return genes that appear in at least 2 datasets
        return [gene for gene, count in sorted_genes if count >= 2]
    
    def _analyze_with_llm(
        self, 
        human_sets: List[GeneSet], 
        mouse_sets: List[GeneSet],
        common_human_genes: List[str],
        common_mouse_genes: List[str]
    ) -> Dict[str, Any]:
        """
        Use LLM to analyze gene sets and provide insights.
        
        Args:
            human_sets: List of human gene sets
            mouse_sets: List of mouse gene sets
            common_human_genes: List of common human genes
            common_mouse_genes: List of common mouse genes
            
        Returns:
            Dictionary with analysis results
        """
        # Create a prompt for analysis
        prompt_template = PromptTemplate(
            template="""
            You are an expert bioinformatician analyzing gene sets from GEO datasets.
            
            Please analyze the following information and provide insights:
            
            Human Gene Sets: {human_sets_count} datasets
            Mouse Gene Sets: {mouse_sets_count} datasets
            
            Common Human Genes (top 20): {common_human_genes}
            Common Mouse Genes (top 20): {common_mouse_genes}
            
            Please provide:
            1. Potential biological pathways or functions associated with these common genes
            2. Any notable patterns or relationships between the human and mouse gene sets
            3. Suggestions for further analysis or validation
            
            Keep your analysis concise and focused on the biological significance.
            """,
            input_variables=["human_sets_count", "mouse_sets_count", "common_human_genes", "common_mouse_genes"]
        )
        
        try:
            # Prepare input for the LLM
            input_data = {
                "human_sets_count": len(human_sets),
                "mouse_sets_count": len(mouse_sets),
                "common_human_genes": ", ".join(common_human_genes[:20]),
                "common_mouse_genes": ", ".join(common_mouse_genes[:20])
            }
            
            # Get analysis from LLM
            result = prompt_template.format(**input_data)
            analysis = self.llm.invoke(result)
            
            # Extract the content from the response
            if hasattr(analysis, "content"):
                analysis_text = analysis.content
            else:
                analysis_text = str(analysis)
            
            return {"summary": analysis_text}
            
        except Exception as e:
            print(f"Error during LLM analysis: {str(e)}")
            return {"error": str(e)}
    
    def save_gene_sets(self, filepath: str, format: str = "json"):
        """
        Save gene sets to a file.
        
        Args:
            filepath: Path to save the file
            format: File format ('json' or 'csv')
        """
        if not self.gene_sets:
            print("No gene sets to save.")
            return
        
        if format.lower() == "json":
            # Save as JSON
            with open(filepath, 'w') as f:
                json.dump([gs.dict() for gs in self.gene_sets], f, indent=2)
            
        elif format.lower() == "csv":
            # Convert to DataFrame
            rows = []
            for gs in self.gene_sets:
                for gene in gs.gene_symbols:
                    rows.append({
                        "geo_accession": gs.geo_accession,
                        "organism": gs.organism,
                        "gene_symbol": gene
                    })
            
            df = pd.DataFrame(rows)
            df.to_csv(filepath, index=False)
        
        else:
            raise ValueError(f"Unsupported format: {format}. Use 'json' or 'csv'.")
        
        print(f"Gene sets saved to {filepath}")
    
    def load_gene_sets(self, filepath: str):
        """
        Load gene sets from a file.
        
        Args:
            filepath: Path to the file
        """
        if filepath.endswith(".json"):
            # Load from JSON
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            self.gene_sets = [GeneSet(**item) for item in data]
            
        elif filepath.endswith(".csv"):
            # Load from CSV
            df = pd.read_csv(filepath)
            
            # Group by geo_accession and organism
            grouped = df.groupby(["geo_accession", "organism"])
            
            gene_sets = []
            for (geo_accession, organism), group in grouped:
                gene_symbols = group["gene_symbol"].tolist()
                gene_set = GeneSet(
                    geo_accession=geo_accession,
                    organism=organism,
                    gene_symbols=gene_symbols
                )
                gene_sets.append(gene_set)
            
            self.gene_sets = gene_sets
        
        else:
            raise ValueError(f"Unsupported file format: {filepath}")
        
        print(f"Loaded {len(self.gene_sets)} gene sets from {filepath}")


# Example usage
if __name__ == "__main__":
    # Initialize the miner
    miner = GEOGeneSetMiner(
        llm_provider="azure",
        model_name="o3-mini-gs",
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
    
    # Fetch gene expression data for human samples in the first dataset with human samples
    human_datasets = [ds for ds in datasets if ds.has_human_samples]
    if human_datasets:
        first_human_dataset = human_datasets[0]
        print(f"\nFetching human gene data for {first_human_dataset.geo_accession}...")
        human_gene_set = miner.fetch_gene_expression_data(
            geo_accession=first_human_dataset.geo_accession,
            organism="human"
        )
        
        if human_gene_set:
            print(f"Found {len(human_gene_set.gene_symbols)} human genes")
            print(f"Sample genes: {', '.join(human_gene_set.gene_symbols[:10])}")
    
    # Fetch gene expression data for mouse samples in the first dataset with mouse samples
    mouse_datasets = [ds for ds in datasets if ds.has_mouse_samples]
    if mouse_datasets:
        first_mouse_dataset = mouse_datasets[0]
        print(f"\nFetching mouse gene data for {first_mouse_dataset.geo_accession}...")
        mouse_gene_set = miner.fetch_gene_expression_data(
            geo_accession=first_mouse_dataset.geo_accession,
            organism="mouse"
        )
        
        if mouse_gene_set:
            print(f"Found {len(mouse_gene_set.gene_symbols)} mouse genes")
            print(f"Sample genes: {', '.join(mouse_gene_set.gene_symbols[:10])}")
    
    # Analyze the gene sets
    if miner.gene_sets:
        print("\nAnalyzing gene sets...")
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
    
    # Save the gene sets
    if miner.gene_sets:
        miner.save_gene_sets("geo_gene_sets.json", format="json")
        miner.save_gene_sets("geo_gene_sets.csv", format="csv")
