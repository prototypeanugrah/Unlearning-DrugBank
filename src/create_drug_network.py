"""
Create a drug interaction network using the columns dg_id and dg_interactions.

This script reads drug data from the drugBank_v515_targetExtracted.csv file,
extracts drug IDs and their interactions, and creates a network visualization.
"""

from collections import defaultdict

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


# Load the drug data
def load_drug_data(file_path="./drugBank_v515_targetExtracted.csv"):
    """Load drug data from CSV file."""
    df = pd.read_csv(file_path)
    return df


# Create a dictionary of drug interactions
def create_interaction_dict(df):
    """Create a dictionary of drug interactions."""
    # Create a dictionary to store unique drugs and their interactions
    drug_interactions = defaultdict(set)

    # Process each row in the dataframe
    for _, row in df.iterrows():
        drug_id = row["dg_id"]
        interactions = row.get("dg_interactions", "")

        # Skip if there are no interactions
        if pd.isna(interactions) or interactions == "":
            continue

        # Split the interactions string into individual drug IDs
        interaction_ids = interactions.split(";")

        # Add each interaction to the dictionary
        for target_id in interaction_ids:
            drug_interactions[drug_id].add(target_id)

    return drug_interactions


# Build the network graph
def build_network(interaction_dict):
    """Build a NetworkX graph from the interaction dictionary."""
    G = nx.DiGraph()  # Directed graph since interactions may not be symmetric

    # Add nodes (drugs)
    for drug_id in interaction_dict.keys():
        G.add_node(drug_id)

    # Add edges (interactions)
    for drug_id, interactions in interaction_dict.items():
        for target_id in interactions:
            G.add_edge(drug_id, target_id)

    return G


# Visualize the network
def visualize_network(G, output_file="drug_interaction_network_subset.png"):
    """Visualize the drug interaction network."""
    plt.figure(figsize=(12, 12))

    # Use spring layout for better visualization
    pos = nx.spring_layout(G, k=0.3, iterations=50)

    # Draw nodes
    node_size = [5 + G.degree(node) * 2 for node in G.nodes()]
    nx.draw_networkx_nodes(
        G,
        pos,
        node_size=node_size,
        alpha=0.7,
        node_color="skyblue",
        linewidths=0.5,
        edgecolors="black",
    )

    # Draw edges
    nx.draw_networkx_edges(
        G, pos, width=0.5, alpha=0.5, edge_color="gray", arrows=True, arrowsize=10
    )

    # Draw labels for nodes with high degree (important drugs)
    high_degree_nodes = {node: node for node in G.nodes() if G.degree(node) > 20}
    nx.draw_networkx_labels(G, pos, labels=high_degree_nodes, font_size=8)

    plt.title("Drug Interaction Network")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"Network visualization saved to {output_file}")
    plt.close()


# Generate network statistics
def network_statistics(G):
    """Generate and print statistics about the network."""
    print(f"Number of drugs (nodes): {G.number_of_nodes()}")
    print(f"Number of interactions (edges): {G.number_of_edges()}")

    # Find drugs with most interactions
    degree_dict = dict(G.degree())
    sorted_degrees = sorted(degree_dict.items(), key=lambda x: x[1], reverse=True)

    print("\nTop 10 drugs by number of interactions:")
    for i, (drug, degree) in enumerate(sorted_degrees[:10], 1):
        print(f"{i}. {drug}: {degree} interactions")

    # Calculate network metrics
    # For a directed graph, we should check if it's strongly connected
    if nx.is_strongly_connected(G):
        print(
            f"\nAverage shortest path length: {nx.average_shortest_path_length(G):.2f}"
        )
    else:
        print(
            "\nNetwork is not strongly connected, calculating for largest strongly connected component"
        )
        # Find the largest strongly connected component
        largest_cc = max(nx.strongly_connected_components(G), key=len)
        # largest_subgraph = G.subgraph(largest_cc)
        if len(largest_cc) > 1:
            print(f"Largest strongly connected component has {len(largest_cc)} nodes")
            # print(
            #     f"Average shortest path length in largest component: {nx.average_shortest_path_length(largest_subgraph):.2f}"
            # )

    print(f"Network density: {nx.density(G):.4f}")
    print(
        f"Average clustering coefficient: {nx.average_clustering(G.to_undirected()):.4f}"
    )


# Main function
def main():
    # Load drug data
    print("Loading drug data...")
    df = load_drug_data()

    # Create interaction dictionary
    print("Creating interaction dictionary...")
    interaction_dict = create_interaction_dict(df)

    # Build network
    print("Building network graph...")
    G = build_network(interaction_dict)

    # Print network statistics
    print("\nNetwork Statistics:")
    network_statistics(G)

    # Visualize network
    print("\nVisualizing small subset ofnetwork...")
    subset_G = G.subgraph(list(G.nodes())[:50])
    visualize_network(subset_G)

    # Save network as GraphML for further analysis
    nx.write_graphml(G, "drug_interaction_network.graphml")
    print("Network saved as GraphML file")


if __name__ == "__main__":
    main()
