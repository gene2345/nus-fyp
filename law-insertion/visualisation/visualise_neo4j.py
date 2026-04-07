"""
Visualize Neo4j Law Hierarchy Graph

This script pulls all nodes and relationships from Neo4j and creates
an interactive HTML visualization using pyvis with hierarchical layout.
"""

import os
import sys

from neo4j import GraphDatabase
from pyvis.network import Network
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD


def fetch_graph_from_neo4j(uri, user, password):
    """
    Fetch all nodes and relationships from Neo4j and build a NetworkX graph.
    
    Args:
        uri: Neo4j connection URI
        user: Neo4j username
        password: Neo4j password
    
    Returns:
        NetworkX DiGraph with nodes and edges
    """
    driver = GraphDatabase.driver(uri, auth=(user, password))
    G = nx.DiGraph()
    
    try:
        with driver.session() as session:
            # Fetch all nodes
            print("Fetching nodes from Neo4j...")
            nodes_result = session.run("""
                MATCH (n:LawNode)
                RETURN n.uuid AS uuid, n.type AS type, n.title AS title, n.content AS content
            """)
            
            node_count = 0
            for record in nodes_result:
                node_uuid = record["uuid"]
                node_type = record["type"] or "Unknown"
                node_title = record["title"] or ""
                node_content = record["content"] or ""
                
                G.add_node(
                    node_uuid,
                    type=node_type,
                    title=node_title,
                    content=node_content
                )
                node_count += 1
            
            print(f"✅ Fetched {node_count} nodes")
            
            # Fetch all relationships
            print("Fetching relationships from Neo4j...")
            edges_result = session.run("""
                MATCH (parent:LawNode)-[r:HAS_CHILD]->(child:LawNode)
                RETURN parent.uuid AS parent_uuid, child.uuid AS child_uuid
            """)
            
            edge_count = 0
            for record in edges_result:
                parent_uuid = record["parent_uuid"]
                child_uuid = record["child_uuid"]
                G.add_edge(parent_uuid, child_uuid)
                edge_count += 1
            
            print(f"✅ Fetched {edge_count} relationships")
            
    finally:
        driver.close()
    
    return G


def visualize_hierarchical_graph(G, html_file="law_tree.html", height="800px", width="100%"):
    """
    Create an interactive hierarchical visualization of the graph using pyvis.
    
    Args:
        G: NetworkX DiGraph
        html_file: Output HTML file path
        height: Height of the visualization
        width: Width of the visualization
    """
    # Color mapping for types
    type_colors = {
        "Act": "#1f77b4",           # blue
        "Chapter": "#ff7f0e",       # orange
        "Section": "#2ca02c",       # green
        "Article": "#d62728",       # red
        "Explanations": "#9467bd",  # purple
        "Illustrations": "#8c564b", # brown
        "Exceptions": "#e377c2",    # pink
        "Paragraph": "#17becf"      # teal / cyan
    }

    net = Network(height=height, width=width, directed=True)
    net.barnes_hut()  # spacing helper

    # Disable physics and enable hierarchical layout
    net.set_options("""
    {
      "layout": {
        "hierarchical": {
          "enabled": true,
          "levelSeparation": 150,
          "nodeSpacing": 100,
          "treeSpacing": 200,
          "direction": "UD",
          "sortMethod": "directed"
        }
      },
      "physics": {
        "enabled": false
      }
    }
    """)

    # Compute depth of each node (distance from root)
    roots = [n for n, d in G.in_degree() if d == 0]
    depth_map = {}
    
    def assign_depth(node, level=0):
        depth_map[node] = level
        for child in G.successors(node):
            assign_depth(child, level + 1)
    
    for r in roots:
        assign_depth(r)

    # Add nodes with level and color
    for node, data in G.nodes(data=True):
        node_type = data.get("type", "Unknown")
        node_title = data.get("title", "")
        node_content = data.get("content", "")
        
        # Create a display label (truncate if too long)
        display_label = node_title[:50] + "..." if len(node_title) > 50 else node_title
        
        # Create hover title with full content
        hover_title = f"<b>Type:</b> {node_type}<br><b>Title:</b> {node_title}<br><b>Content:</b> {node_content[:200]}..."
        
        net.add_node(
            node,
            label=display_label or node_type,
            title=hover_title,
            level=depth_map.get(node, 0),
            color=type_colors.get(node_type, "#7f7f7f")  # fallback gray
        )

    # Add edges
    for source, target in G.edges():
        net.add_edge(source, target)

    # Save HTML
    net.show(html_file, notebook=False)
    print(f"✅ Graph saved as {html_file}")


def main():
    """
    Main function to fetch data from Neo4j and create visualization.
    """
    print("=" * 70)
    print("Neo4j Law Hierarchy Visualization")
    print("=" * 70)
    
    # Fetch graph from Neo4j
    print(f"\n📊 Connecting to Neo4j at {NEO4J_URI}...")
    G = fetch_graph_from_neo4j(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    
    if len(G.nodes()) == 0:
        print("⚠️  No nodes found in Neo4j database!")
        print("Please run the insertion process first.")
        return
    
    print(f"\n📈 Graph Statistics:")
    print(f"   - Total Nodes: {len(G.nodes())}")
    print(f"   - Total Edges: {len(G.edges())}")
    print(f"   - Root Nodes: {len([n for n, d in G.in_degree() if d == 0])}")
    
    # Create visualization
    print(f"\n🎨 Creating visualization...")
    visualize_hierarchical_graph(G)
    
    print("\n" + "=" * 70)
    print("✅ Visualization complete!")
    print("Open 'law_tree.html' in your browser to view the graph.")
    print("=" * 70)


if __name__ == "__main__":
    main()
