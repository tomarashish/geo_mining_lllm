#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Synthetic Gene Expression Data
--------------------------------------
This script generates synthetic gene expression data for demonstrating the 
differential gene expression analysis pipeline.

Author: Cline
Date: December 4, 2025
"""

import os
import numpy as np
import pandas as pd
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm

# Set random seed for reproducibility
np.random.seed(42)

def generate_gene_ids(n_genes, gene_type='ensembl'):
    """
    Generate synthetic gene IDs.
    
    Args:
        n_genes (int): Number of gene IDs to generate
        gene_type (str): Type of gene ID to generate ('ensembl', 'entrez')
        
    Returns:
        list: List of gene IDs
    """
    if gene_type == 'ensembl':
        # Format: ENSG00000123456
        return [f"ENSG{str(100000000000 + i)[-11:]}" for i in range(n_genes)]
    elif gene_type == 'entrez':
        # Format: 12345
        return [str(10000 + i) for i in range(n_genes)]
    else:
        # Generic format
        return [f"gene_{i}" for i in range(n_genes)]

def generate_sample_ids(n_samples, condition1_prefix='control', condition2_prefix='treatment'):
    """
    Generate sample IDs.
    
    Args:
        n_samples (int): Total number of samples to generate
        condition1_prefix (str): Prefix for condition 1 samples
        condition2_prefix (str): Prefix for condition 2 samples
        
    Returns:
        list: List of sample IDs
        list: List of condition 1 sample IDs
        list: List of condition 2 sample IDs
    """
    n_samples_per_condition = n_samples // 2
    
    condition1_samples = [f"{condition1_prefix}_{i+1}" for i in range(n_samples_per_condition)]
    condition2_samples = [f"{condition2_prefix}_{i+1}" for i in range(n_samples_per_condition)]
    
    all_samples = condition1_samples + condition2_samples
    
    return all_samples, condition1_samples, condition2_samples

def generate_expression_data(n_genes, n_samples, n_de_genes=200, fc_range=(1.5, 3), dispersion=0.4, base_expr_mean=5, base_expr_sd=1):
    """
    Generate synthetic expression data.
    
    Args:
        n_genes (int): Number of genes to generate
        n_samples (int): Total number of samples
        n_de_genes (int): Number of differentially expressed genes
        fc_range (tuple): Range of fold changes (min, max)
        dispersion (float): Expression dispersion parameter
        base_expr_mean (float): Base expression mean
        base_expr_sd (float): Base expression standard deviation
        
    Returns:
        DataFrame: Expression data
        list: Differentially expressed gene IDs
        dict: Dictionary mapping genes to their true fold changes
    """
    # Generate gene IDs
    gene_ids = generate_gene_ids(n_genes)
    
    # Generate sample IDs
    sample_ids, condition1_samples, condition2_samples = generate_sample_ids(n_samples)
    
    # Base expression levels for all genes (log2 scale)
    base_expression = np.random.normal(base_expr_mean, base_expr_sd, n_genes)
    
    # Generate expression matrix (genes x samples)
    expression_matrix = np.zeros((n_genes, n_samples))
    
    # Fill with random noise around base expression for each gene
    for i in range(n_genes):
        # Add gene-specific dispersion
        gene_dispersion = np.random.uniform(dispersion * 0.5, dispersion * 1.5)
        expression_matrix[i, :] = np.random.normal(base_expression[i], gene_dispersion, n_samples)
    
    # Select genes to be differentially expressed
    de_genes_idx = np.random.choice(range(n_genes), size=n_de_genes, replace=False)
    
    # Generate fold changes for DE genes (log2 scale)
    fold_changes = []
    for _ in range(n_de_genes):
        # Randomly choose up or down regulation
        direction = np.random.choice([-1, 1])
        # Generate fold change in specified range
        fc = np.random.uniform(np.log2(fc_range[0]), np.log2(fc_range[1]))
        fold_changes.append(direction * fc)
    
    # Apply fold changes to DE genes in condition 2
    n_samples_per_condition = n_samples // 2
    for i, idx in enumerate(de_genes_idx):
        expression_matrix[idx, n_samples_per_condition:] += fold_changes[i]
    
    # Convert to raw counts (2^expression)
    raw_counts = 2 ** expression_matrix
    
    # Add some zeros to simulate genes with no expression in some samples
    zero_mask = np.random.rand(*raw_counts.shape) < 0.1  # 10% of values will be zeros
    raw_counts[zero_mask] = 0
    
    # Convert to integers
    raw_counts = np.round(raw_counts).astype(int)
    
    # Create DataFrame
    expr_df = pd.DataFrame(raw_counts, index=gene_ids, columns=sample_ids)
    
    # Create dictionary of true fold changes
    true_fc_dict = {gene_ids[idx]: 2**fold_changes[i] for i, idx in enumerate(de_genes_idx)}
    
    # Get list of DE gene IDs
    de_gene_ids = [gene_ids[idx] for idx in de_genes_idx]
    
    return expr_df, de_gene_ids, true_fc_dict

def generate_metadata(sample_ids, condition1_samples, condition2_samples):
    """
    Generate metadata for samples.
    
    Args:
        sample_ids (list): List of all sample IDs
        condition1_samples (list): List of condition 1 sample IDs
        condition2_samples (list): List of condition 2 sample IDs
        
    Returns:
        DataFrame: Metadata
    """
    metadata = []
    
    for sample_id in sample_ids:
        if sample_id in condition1_samples:
            condition = 'control'
        else:
            condition = 'treatment'
            
        metadata.append({
            'sample_id': sample_id,
            'condition': condition,
            'batch': np.random.choice(['batch1', 'batch2']),  # Add a batch effect
            'gender': np.random.choice(['M', 'F']),           # Add some demographics
            'age': np.random.randint(20, 80)
        })
    
    return pd.DataFrame(metadata)

def plot_expression_distribution(expr_df, condition1_samples, condition2_samples, output_file=None):
    """
    Plot distribution of expression values.
    
    Args:
        expr_df (DataFrame): Expression data
        condition1_samples (list): List of condition 1 sample IDs
        condition2_samples (list): List of condition 2 sample IDs
        output_file (str, optional): Path to save plot
    """
    plt.figure(figsize=(12, 6))
    
    # Plot distribution for condition 1
    condition1_data = expr_df[condition1_samples].values.flatten()
    condition1_data = condition1_data[condition1_data > 0]  # Remove zeros for log plot
    plt.hist(np.log2(condition1_data), bins=50, alpha=0.5, label='Control')
    
    # Plot distribution for condition 2
    condition2_data = expr_df[condition2_samples].values.flatten()
    condition2_data = condition2_data[condition2_data > 0]  # Remove zeros for log plot
    plt.hist(np.log2(condition2_data), bins=50, alpha=0.5, label='Treatment')
    
    plt.title('Distribution of Expression Values (log2)')
    plt.xlabel('log2(Expression)')
    plt.ylabel('Frequency')
    plt.legend()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()

def plot_pca(expr_df, metadata, output_file=None):
    """
    Plot PCA of expression data.
    
    Args:
        expr_df (DataFrame): Expression data
        metadata (DataFrame): Sample metadata
        output_file (str, optional): Path to save plot
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    
    # Log transform and standardize data
    log_data = np.log2(expr_df.replace(0, 1)).T  # Replace zeros with 1 to avoid -inf
    scaled_data = StandardScaler().fit_transform(log_data)
    
    # Run PCA
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(scaled_data)
    
    # Create DataFrame with PCA results
    pca_df = pd.DataFrame({
        'PC1': pca_result[:, 0],
        'PC2': pca_result[:, 1],
        'sample_id': expr_df.columns
    })
    
    # Merge with metadata
    pca_df = pca_df.merge(metadata, on='sample_id')
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue='condition', style='batch', s=100)
    
    # Label points with sample IDs
    for i, point in pca_df.iterrows():
        plt.text(point['PC1'] + 0.2, point['PC2'] + 0.2, point['sample_id'], 
                 fontsize=8, alpha=0.7)
    
    plt.title('PCA of Expression Data')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()

def plot_true_vs_measured_fc(true_fc_dict, measured_fc_dict, output_file=None):
    """
    Plot true vs measured fold changes.
    
    Args:
        true_fc_dict (dict): Dictionary of true fold changes
        measured_fc_dict (dict): Dictionary of measured fold changes
        output_file (str, optional): Path to save plot
    """
    # Collect genes that are in both dictionaries
    common_genes = set(true_fc_dict.keys()).intersection(set(measured_fc_dict.keys()))
    
    if not common_genes:
        print("No common genes found between true and measured fold changes.")
        return
    
    # Extract fold changes for common genes
    true_fc = [np.log2(true_fc_dict[gene]) for gene in common_genes]
    measured_fc = [np.log2(measured_fc_dict[gene]) for gene in common_genes]
    
    # Calculate correlation
    correlation = np.corrcoef(true_fc, measured_fc)[0, 1]
    
    # Plot
    plt.figure(figsize=(10, 8))
    plt.scatter(true_fc, measured_fc, alpha=0.5)
    plt.axline([0, 0], [1, 1], color='red', linestyle='--', label='y=x')
    
    plt.title(f'True vs Measured Log2 Fold Changes (r = {correlation:.2f})')
    plt.xlabel('True Log2 Fold Change')
    plt.ylabel('Measured Log2 Fold Change')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()

def calculate_measured_fc(expr_df, condition1_samples, condition2_samples):
    """
    Calculate measured fold changes from expression data.
    
    Args:
        expr_df (DataFrame): Expression data
        condition1_samples (list): List of condition 1 sample IDs
        condition2_samples (list): List of condition 2 sample IDs
        
    Returns:
        dict: Dictionary mapping genes to their measured fold changes
    """
    # Calculate mean expression for each condition
    mean_expr1 = expr_df[condition1_samples].mean(axis=1)
    mean_expr2 = expr_df[condition2_samples].mean(axis=1)
    
    # Calculate fold changes
    fold_changes = mean_expr2 / mean_expr1
    
    # Convert to dictionary
    measured_fc_dict = fold_changes.to_dict()
    
    return measured_fc_dict

def main():
    parser = argparse.ArgumentParser(description='Generate synthetic gene expression data')
    
    parser.add_argument('--output_dir', default='sample_data', help='Output directory')
    parser.add_argument('--n_genes', type=int, default=10000, help='Number of genes')
    parser.add_argument('--n_samples', type=int, default=10, help='Number of samples (should be even)')
    parser.add_argument('--n_de_genes', type=int, default=500, help='Number of differentially expressed genes')
    parser.add_argument('--min_fc', type=float, default=1.5, help='Minimum fold change')
    parser.add_argument('--max_fc', type=float, default=4.0, help='Maximum fold change')
    parser.add_argument('--plots', action='store_true', help='Generate plots')
    
    args = parser.parse_args()
    
    # Validate inputs
    if args.n_samples % 2 != 0:
        args.n_samples += 1
        print(f"Number of samples adjusted to {args.n_samples} to be even")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Generating synthetic expression data with {args.n_genes} genes and {args.n_samples} samples")
    
    # Generate expression data
    expr_df, de_genes, true_fc_dict = generate_expression_data(
        n_genes=args.n_genes,
        n_samples=args.n_samples,
        n_de_genes=args.n_de_genes,
        fc_range=(args.min_fc, args.max_fc)
    )
    
    # Generate sample IDs
    sample_ids, condition1_samples, condition2_samples = generate_sample_ids(args.n_samples)
    
    # Generate metadata
    metadata = generate_metadata(sample_ids, condition1_samples, condition2_samples)
    
    # Save expression data
    expr_file = os.path.join(args.output_dir, 'expression_data.csv')
    expr_df.to_csv(expr_file)
    print(f"Expression data saved to {expr_file}")
    
    # Save metadata
    meta_file = os.path.join(args.output_dir, 'metadata.csv')
    metadata.to_csv(meta_file, index=False)
    print(f"Metadata saved to {meta_file}")
    
    # Save true DE genes
    de_genes_file = os.path.join(args.output_dir, 'true_de_genes.txt')
    with open(de_genes_file, 'w') as f:
        for gene in de_genes:
            f.write(f"{gene}\t{true_fc_dict[gene]}\n")
    print(f"True DE genes saved to {de_genes_file}")
    
    if args.plots:
        print("Generating plots...")
        
        # Plot expression distribution
        plot_expression_distribution(
            expr_df, 
            condition1_samples, 
            condition2_samples,
            os.path.join(args.output_dir, 'expression_distribution.png')
        )
        
        # Plot PCA
        plot_pca(expr_df, metadata, os.path.join(args.output_dir, 'pca_plot.png'))
        
        # Calculate measured fold changes
        measured_fc_dict = calculate_measured_fc(expr_df, condition1_samples, condition2_samples)
        
        # Plot true vs measured fold changes
        plot_true_vs_measured_fc(
            true_fc_dict, 
            measured_fc_dict, 
            os.path.join(args.output_dir, 'true_vs_measured_fc.png')
        )
        
        print("Plots saved to the output directory")
    
    print("\nSample data generation complete!")
    print(f"Total genes: {args.n_genes}")
    print(f"Differentially expressed genes: {args.n_de_genes}")
    print(f"Control samples: {', '.join(condition1_samples)}")
    print(f"Treatment samples: {', '.join(condition2_samples)}")
    print("\nTo run the analysis with this data:")
    print(f"python gene_expression_analysis.py --expr {expr_file} --meta {meta_file} --group1 {' '.join(condition1_samples)} --group2 {' '.join(condition2_samples)}")


if __name__ == "__main__":
    main()
