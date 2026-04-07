"""
GraphRAG MVP - Legal Knowledge Graph Query System

This module implements a Graph Retrieval-Augmented Generation (GraphRAG) system for
querying a legal knowledge graph containing:
- LawNodes: Hierarchical legal provisions (Act, Chapter, Section, Article, etc.)
- CaseNodes: Legal case analysis (Facts, Rules, Issues, Interpretations)
- Relationships: REFERENCES (Rule→Law), HAS_NODE (Master→Node), RAISES_FACT, RAISES_RULE,
  INTERPRETS, HAS_CHILD

Query Flow:
1. User query → Vector search for relevant nodes
2. Graph traversal via strategy (IRAC-aware)
3. Format graph context for LLM
4. LLM generates answer with legal reasoning
"""

import numpy as np
import lancedb
from typing import List, Dict, Optional, Tuple
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Import data models and enums
from models import SearchStrategy, GraphNode, GraphPath, QueryResult

# Import strategy functions
from strategies import (
    strategy_find_best_path,
    strategy_issue_hub,
    strategy_reasoning_chain,
    strategy_find_similar_cases,
    strategy_find_from_law,
    strategy_law_tree_explorer,
)


# ============================================================================
# GraphRAG Core Class
# ============================================================================

class LegalGraphRAG:
    """
    Main GraphRAG system for legal knowledge graph queries
    """
    
    def __init__(
        self,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        law_lancedb_path: str,
        law_lancedb_table: str,
        case_lancedb_path: str = None,
        case_lancedb_tables: Dict[str, str] = None,
        openai_api_key: str = None,
        embedding_model: str = "all-mpnet-base-v2"
    ):
        """
        Initialize GraphRAG system with support for both law and case nodes
        
        Args:
            neo4j_uri: Neo4j connection URI
            neo4j_user: Neo4j username
            neo4j_password: Neo4j password
            law_lancedb_path: Path to LanceDB for law nodes
            law_lancedb_table: LanceDB table name for law nodes
            case_lancedb_path: Path to LanceDB for case nodes (optional)
            case_lancedb_tables: Dict with keys 'facts', 'rules', 'issues', 'interpretations', 'applications', 'conclusions', 'masters' (optional)
            openai_api_key: OpenAI API key
            embedding_model: SentenceTransformer model name
        """
        # Neo4j connection
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        
        # LanceDB connections for law nodes
        self.law_db = lancedb.connect(law_lancedb_path)
        self.law_table_name = law_lancedb_table
        
        # LanceDB connections for case nodes (optional)
        self.case_db = None
        self.case_tables = {}
        if case_lancedb_path and case_lancedb_tables:
            self.case_db = lancedb.connect(case_lancedb_path)
            self.case_tables = case_lancedb_tables  # {'facts': ..., 'rules': ..., 'issues': ..., 'interpretations': ..., 'applications': ..., 'conclusions': ..., 'masters': ...}
            print(f"✓ Case node vector DBs loaded: {list(case_lancedb_tables.keys())}")
        
        # Embedding model
        self.embedding_model = SentenceTransformer(embedding_model, device='cpu')
        
        # LLM
        if openai_api_key:
            self.llm = ChatOpenAI(
                model_name="gpt-4o",
                temperature=0,
                openai_api_key=openai_api_key
            )
        else:
            self.llm = None
            print("⚠️  No OpenAI API key provided - LLM features disabled")
        
        print("✓ GraphRAG system initialized")
    
    def close(self):
        """Close database connections"""
        self.driver.close()
    
    # ========================================================================
    # Vector Search
    # ========================================================================
    
    def get_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for text"""
        text = text or ""
        return self.embedding_model.encode(text, batch_size=16)
    
    def vector_search(
        self,
        query: str,
        top_k: int = 5,
        node_type_filter: Optional[str] = None,
        search_scope: str = "all"  # "all", "law", "case", "facts", "rules", "issues", "interpretations", "applications", "conclusions", "masters"
    ) -> List[Dict]:
        """
        Search for relevant nodes using vector similarity across multiple databases
        
        Args:
            query: Search query
            top_k: Number of results per database
            node_type_filter: Filter by node type (optional)
            search_scope: Which databases to search ("all", "law", "case", "facts", "rules", "issues", "interpretations", "applications", "conclusions", "masters")
            
        Returns:
            List of matching nodes with uuid, title, content, type, label
        """
        law_results = []
        case_results = []
        query_embedding = self.get_embedding(query)
        
        # Search law nodes
        if search_scope in ["all", "law"]:
            try:
                table = self.law_db.open_table(self.law_table_name)
                search = table.search(query_embedding, vector_column_name="embedding").metric("cosine")
                
                if node_type_filter:
                    search = search.where(f"type = '{node_type_filter}'")
                
                results = search.limit(top_k).to_pandas()
                
                for _, row in results.iterrows():
                    law_results.append({
                        "uuid": row["uuid"],
                        "title": row.get("title", ""),
                        "content": row.get("content", ""),
                        "type": row.get("type", ""),
                        "label": "LawNode",
                        "source_db": "law_nodes"
                    })
            except Exception as e:
                print(f"   ⚠️  Law vector search error: {e}")
        
        # Search case nodes
        if self.case_db and search_scope in ["all", "case", "facts", "rules", "issues", "interpretations", "applications", "conclusions", "masters"]:
            # Determine which case tables to search
            tables_to_search = []
            if search_scope == "all" or search_scope == "case":
                tables_to_search = list(self.case_tables.items())
            elif search_scope in self.case_tables:
                tables_to_search = [(search_scope, self.case_tables[search_scope])]
            
            # Calculate how many results to get from each case table
            results_per_table = max(1, top_k // len(tables_to_search)) if tables_to_search else top_k
            
            for case_type, table_name in tables_to_search:
                try:
                    table = self.case_db.open_table(table_name)
                    search = table.search(query_embedding, vector_column_name="embedding").metric("cosine")
                    
                    if node_type_filter:
                        search = search.where(f"type = '{node_type_filter}'")
                    
                    results = search.limit(results_per_table).to_pandas()
                    
                    for _, row in results.iterrows():
                        # CaseNodes use node_id, not title
                        node_id = row.get("node_id", "")
                        
                        # For master nodes, use content as title; for others use node_id
                        if case_type == "masters":
                            title = row.get("content", "")[:100]  # Use first 100 chars as title
                        else:
                            title = node_id if node_id else row.get("content", "")[:50]
                        
                        case_results.append({
                            "uuid": row["uuid"],
                            "title": title,
                            "content": row.get("content", ""),
                        "type": row.get("type", case_type),  # fact, rule, issue, etc.
                            "label": "CaseNode",
                            "source_db": f"case_nodes_{case_type}"
                        })
                except Exception as e:
                    print(f"   ⚠️  Case vector search error ({case_type}): {e}")
        
        # Balance results when search_scope="all"
        if search_scope == "all":
            # Return equal numbers of law and case nodes
            # If top_k=15, return 15 law + 15 case = 30 total
            all_results = law_results[:top_k] + case_results[:top_k]
            print(f"   📊 Balanced results: {len(law_results[:top_k])} law nodes + {len(case_results[:top_k])} case nodes")
            return all_results
        elif search_scope == "law":
            return law_results[:top_k]
        else:  # case, facts, rules, issues, interpretations, masters
            return case_results[:top_k]
    
    # ========================================================================
    # Graph Traversal
    # ========================================================================
    
    def get_node_with_context(self, tx, node_uuid: str, max_depth: int = 2) -> Dict:
        """
        Fetch node with multi-hop neighborhood context
        
        Args:
            tx: Neo4j transaction
            node_uuid: Node UUID
            max_depth: Maximum traversal depth
            
        Returns:
            Node with connected nodes and relationships
        """
        query = f"""
        MATCH path = (n {{uuid: $uuid}})-[r*0..{max_depth}]-(connected)
        WHERE n:LawNode OR n:CaseNode
        WITH n, connected, path, relationships(path) as rels
        RETURN n, 
               collect(DISTINCT connected) as connected_nodes,
               collect(DISTINCT [rel in rels | {{type: type(rel), explanation: rel.explanation, category: rel.category}}]) as rel_info,
               collect(DISTINCT path) as paths
        LIMIT 100
        """
        
        result = tx.run(query, uuid=node_uuid).single()
        
        if not result:
            return None
        
        n = result["n"]
        connected = result["connected_nodes"]
        rel_info = result["rel_info"]
        
        # Determine node label
        node_labels = list(n.labels)
        node_label = "LawNode" if "LawNode" in node_labels else "CaseNode"
        
        # Build relationship map with explanations
        relationships_with_props = []
        for rel_data in rel_info:
            if rel_data:
                for rel in rel_data:
                    if rel and rel.get('type'):
                        relationships_with_props.append({
                            'type': rel['type'],
                            'explanation': rel.get('explanation'),
                            'category': rel.get('category')
                        })
        
        return {
            "uuid": n["uuid"],
            "title": n.get("title", ""),
            "content": n.get("content", ""),
            "type": n.get("type", ""),
            "label": node_label,
            "connected_nodes": [
                {
                    "uuid": c["uuid"],
                    "title": c.get("title", ""),
                    "content": c.get("content", ""),
                    "type": c.get("type", ""),
                    "label": "LawNode" if "LawNode" in list(c.labels) else "CaseNode"
                }
                for c in connected if c
            ],
            "relationships": relationships_with_props
        }
    
    def find_reasoning_chain(self, tx, start_uuid: str, end_uuid: str = None) -> List[Dict]:
        """
        Find reasoning chain between case nodes using actual graph relationships.
        Traverses: RAISES_FACT, RAISES_RULE, INTERPRETS, REFERENCES
        
        Args:
            tx: Neo4j transaction
            start_uuid: Starting case node UUID
            end_uuid: Ending case node UUID (optional)
            
        Returns:
            List of paths showing reasoning chains
        """
        if end_uuid:
            # Find path between two specific nodes
            query = """
            MATCH path = shortestPath((start:CaseNode {uuid: $start_uuid})-[*1..6]-(end:CaseNode {uuid: $end_uuid}))
            RETURN path
            LIMIT 10
            """
            result = tx.run(query, start_uuid=start_uuid, end_uuid=end_uuid)
        else:
            # Find all reasoning chains from start node (traverse any case relationships)
            query = """
            MATCH path = (start:CaseNode {uuid: $start_uuid})-[*1..3]-(connected:CaseNode)
            WHERE connected.type IN ['interpretation', 'issue', 'rule', 'fact', 'application', 'conclusion']
            RETURN path
            LIMIT 20
            """
            result = tx.run(query, start_uuid=start_uuid)
        
        paths = []
        for record in result:
            path = record["path"]
            nodes = []
            rels = []
            
            for node in path.nodes:
                nodes.append({
                    "uuid": node["uuid"],
                    "title": node.get("title", ""),
                    "content": node.get("content", ""),
                    "type": node.get("type", ""),
                    "label": "CaseNode"
                })
            
            for rel in path.relationships:
                rel_data = {
                    "type": rel.type,
                    "explanation": rel.get("explanation"),
                    "category": rel.get("category")
                }
                rels.append(rel_data)
            
            paths.append({"nodes": nodes, "relationships": rels})
        
        return paths
    
    # ========================================================================
    # Advanced Search Strategies
    # ========================================================================
    # Each method below is a thin wrapper that delegates to the corresponding
    # function in strategies/. To add a new strategy:
    #   1. Create strategies/strategy_<name>.py with a top-level function
    #   2. Add a wrapper method here
    #   3. Add the enum value to SearchStrategy in models.py
    #   4. Add the dispatch case in the query() method's strategy selector
    
    def strategy_find_best_path(
        self,
        tx,
        seed_nodes: List[Dict],
        user_query: str,
        max_path_length: int = 6,
        top_k_paths: int = 1,
        top_k_start: int = 5,
        top_k_end: int = 5
    ) -> Tuple[List[Dict], Dict, List[Dict]]:
        """Strategy: Find Best Path — precision-focused IRAC pathfinding"""
        return strategy_find_best_path(
            tx, seed_nodes, user_query, self.llm, self.vector_search,
            max_path_length, top_k_paths, top_k_start, top_k_end
        )

    def strategy_issue_hub(
        self,
        tx,
        seed_nodes: List[Dict],
        user_query: str,
        top_k_issues: int = 1
    ) -> Tuple[List[Dict], Dict, List[Dict]]:
        """Strategy: Issue Hub — find Issue starting nodes, expand all connected IRAC nodes"""
        return strategy_issue_hub(
            tx, seed_nodes, user_query, self.vector_search, top_k_issues
        )

    def strategy_reasoning_chain(
        self,
        tx,
        seed_nodes: List[Dict],
        user_query: str,
        top_k_apps: int = 1
    ) -> Tuple[List[Dict], Dict, List[Dict]]:
        """Strategy: Reasoning Chain — Application starting nodes for IRAC chain walking"""
        return strategy_reasoning_chain(
            tx, seed_nodes, user_query, self.vector_search, top_k_apps
        )

    def strategy_find_similar_cases(
        self,
        tx,
        seed_nodes: List[Dict],
        user_query: str,
        top_k_seeds: int = 1
    ) -> Tuple[List[Dict], Dict, List[Dict]]:
        """Strategy: Find Similar Cases — select source case_masters, then cross-case comparison via shared LawNodes"""
        return strategy_find_similar_cases(
            tx, seed_nodes, user_query, self.vector_search, top_k_seeds
        )

    def strategy_find_from_law(
        self,
        tx,
        seed_nodes: List[Dict],
        user_query: str,
        top_k_laws: int = 1
    ) -> Tuple[List[Dict], Dict, List[Dict]]:
        """Strategy: Find From Law — LawNode starting nodes for case discovery"""
        return strategy_find_from_law(
            tx, seed_nodes, user_query, self.vector_search, top_k_laws,
            llm=self.llm
        )

    def strategy_law_tree_explorer(
        self,
        tx,
        seed_nodes: List[Dict],
        user_query: str,
        top_k_laws: int = 1
    ) -> Tuple[List[Dict], Dict, List[Dict]]:
        """Strategy: Law Tree Explorer — LawNode starting nodes for hierarchical traversal with Issue annotation"""
        return strategy_law_tree_explorer(
            tx, seed_nodes, user_query, self.vector_search, top_k_laws,
            llm=self.llm
        )


    # ========================================================================
    # Context Formatting
    # ========================================================================
    
    def format_graph_context(
        self,
        seed_nodes: List[Dict],
        graph_data: List[Dict],
        reasoning_chains: List[Dict] = None
    ) -> str:
        """
        Format graph data into readable context for LLM
        
        Args:
            seed_nodes: Initial nodes from vector search
            graph_data: Connected nodes from graph traversal
            reasoning_chains: Reasoning paths between case nodes
            
        Returns:
            Formatted string for LLM prompt
        """
        context_parts = []
        
        # Seed nodes
        context_parts.append("=== RELEVANT NODES (from vector search) ===\n")
        for i, node in enumerate(seed_nodes, 1):
            context_parts.append(f"\n[Node {i}]")
            context_parts.append(f"Type: {node.get('type', 'Unknown')}")
            context_parts.append(f"Title: {node.get('title', 'N/A')}")
            content = node.get('content', '')
            if len(content) > 300:
                content = content[:300] + "..."
            context_parts.append(f"Content: {content}")
            
            # Include reasoning explanations if present
            reasoning_explanations = node.get('reasoning_explanations', [])
            if reasoning_explanations:
                context_parts.append(f"Reasoning:")
                for reasoning in reasoning_explanations:
                    explanation = reasoning.get('explanation', '')
                    category = reasoning.get('category', '')
                    if explanation:
                        category_str = f" [{category}]" if category else ""
                        context_parts.append(f"  • {explanation}{category_str}")
            
            # Include cited_by or reasoning_from metadata
            if node.get('cited_by'):
                context_parts.append(f"Cited by: {node['cited_by']}")
            if node.get('reasoning_from'):
                context_parts.append(f"Reasoning from: {node['reasoning_from']}")
        
        # Connected nodes
        if graph_data:
            context_parts.append("\n\n=== CONNECTED NODES (from graph traversal) ===\n")
            for i, node_data in enumerate(graph_data, 1):
                context_parts.append(f"\n[Central Node {i}]")
                context_parts.append(f"UUID: {node_data.get('uuid')}")
                context_parts.append(f"Label: {node_data.get('label')}")
                context_parts.append(f"Type: {node_data.get('type')}")
                context_parts.append(f"Title: {node_data.get('title')}")
                
                connected = node_data.get('connected_nodes', [])
                if connected:
                    context_parts.append(f"\nConnected to {len(connected)} nodes:")
                    for conn in connected[:5]:  # Limit to 5 for brevity
                        context_parts.append(f"  - [{conn.get('label')}] {conn.get('title')} ({conn.get('type')})")
                
                # Include relationship explanations if present (especially REASONING)
                relationships = node_data.get('relationships', [])
                reasoning_rels = [r for r in relationships if r.get('type') == 'REASONING' and r.get('explanation')]
                if reasoning_rels:
                    context_parts.append(f"\nReasoning Connections:")
                    for rel in reasoning_rels[:10]:  # Limit to 10 reasoning explanations
                        if rel.get('explanation'):
                            category = f" [{rel.get('category')}]" if rel.get('category') else ""
                            context_parts.append(f"  • {rel['explanation']}{category}")
        
        # Reasoning chains
        if reasoning_chains:
            context_parts.append("\n\n=== REASONING CHAINS ===\n")
            for i, chain in enumerate(reasoning_chains, 1):
                context_parts.append(f"\n[Chain {i}]")
                nodes = chain.get('nodes', [])
                rels = chain.get('relationships', [])
                
                for j, node in enumerate(nodes):
                    context_parts.append(f"  {j+1}. [{node.get('type')}] {node.get('title')}")
                    if j < len(rels):
                        rel = rels[j]
                        # Handle both old format (string) and new format (dict)
                        if isinstance(rel, dict):
                            rel_type = rel.get('type', 'UNKNOWN')
                            explanation = rel.get('explanation')
                            category = rel.get('category')
                            
                            context_parts.append(f"     --[{rel_type}]-->")
                            if explanation:
                                context_parts.append(f"     Reasoning: {explanation}")
                            if category:
                                context_parts.append(f"     Category: {category}")
                        else:
                            # Old format compatibility
                            context_parts.append(f"     --[{rel}]-->")
        
        return "\n".join(context_parts)
    
    # ========================================================================
    # LLM Query
    # ========================================================================
    
    def query_with_llm(self, user_query: str, graph_context: str) -> str:
        """
        Query LLM with graph context
        
        Args:
            user_query: User's question
            graph_context: Formatted graph context
            
        Returns:
            LLM response
        """
        prompt = ChatPromptTemplate.from_template("""
You are a legal reasoning assistant with access to a comprehensive legal knowledge graph.

The graph contains:
- **LawNodes**: Legal provisions (Acts, Chapters, Sections, Articles, etc.)
- **CaseNodes**: Legal case analysis with Facts, Rules, Issues, Interpretations
- **Relationships**: Rules REFERENCE Laws, Issues RAISE Facts/Rules, Interpretations INTERPRET Rules

You have been provided with relevant nodes and their connections from the graph.

**User Query:**
{query}

**Graph Context:**
{context}

**Instructions:**
1. Analyze the provided graph context carefully
2. Identify relevant legal provisions and case precedents
3. Trace reasoning chains if present
4. Provide a comprehensive answer that:
   - Directly addresses the user's query
   - References specific nodes (by title/type) from the graph
   - Explains legal reasoning and connections
   - Cites relevant legal provisions and case analysis
5. If the context is insufficient, state what additional information would be needed

**Answer:**
""")
        
        chain = prompt | self.llm | StrOutputParser()
        
        response = chain.invoke({
            "query": user_query,
            "context": graph_context
        })
        
        return response
    
    # ========================================================================
    # Main Query Interface
    # ========================================================================
    
    def query(
        self,
        user_query: str,
        top_k: int = 5,
        max_depth: int = 2,
        include_reasoning_chains: bool = True,
        strategy: SearchStrategy = SearchStrategy.BASIC,
        top_paths: int = None
    ) -> QueryResult:
        """
        Main query interface - complete GraphRAG pipeline
        
        Args:
            user_query: User's natural language query
            top_k: Number of initial nodes to retrieve
            max_depth: Graph traversal depth (for basic strategy)
            include_reasoning_chains: Whether to find reasoning chains
            strategy: Search strategy to use (BASIC, FIND_BEST_PATH, ISSUE_HUB, REASONING_CHAIN)
            top_paths: Controls the number of starting/entry nodes (or output paths for FIND_BEST_PATH).
                       Maps to: top_k_paths (output paths), top_k_issues (Issue starting nodes),
                       top_k_apps (Application starting nodes), top_k_seeds (source case_masters),
                       top_k_laws (LawNode entry points). If None, falls back to 1.
            
        Returns:
            QueryResult with nodes, paths, and LLM response
        """
        print(f"\n{'='*70}")
        print(f"QUERY: {user_query}")
        print(f"STRATEGY: {strategy.value.upper()}")
        print(f"{'='*70}\n")
        
        exploration_stats = {}
        exploration_log = []  # Track all nodes explored
        
        # Step 1: Vector search for relevant nodes
        print("1. Performing vector search...")
        
        # Advanced strategies do their own targeted vector searches internally,
        # matching the skeleton defined on the frontend:
        #   - BASIC:              search_scope="all" (LawNode + all CaseNode tables)
        #   - ISSUE_HUB:          Issues table ONLY (done inside strategy)
        #   - REASONING_CHAIN:    Applications table ONLY (done inside strategy)
        #   - FIND_BEST_PATH:     Facts + Conclusions ONLY (done inside strategy)
        #   - FIND_SIMILAR_CASES: Rules, Issues, Facts, Interps (done inside strategy)
        # For advanced strategies we still pass seed_nodes (empty list) so the
        # strategy function signature is satisfied, but we do NOT include them
        # in the final context — only strategy_nodes matter.
        
        ADVANCED_STRATEGIES = {
            SearchStrategy.FIND_BEST_PATH,
            SearchStrategy.ISSUE_HUB,
            SearchStrategy.REASONING_CHAIN,
            SearchStrategy.FIND_SIMILAR_CASES,
            SearchStrategy.FIND_FROM_LAW,
            SearchStrategy.LAW_TREE_EXPLORER,
        }
        
        if strategy in ADVANCED_STRATEGIES:
            # Advanced strategies handle their own vector search;
            # pass an empty seed list (they don't use it for retrieval).
            seed_nodes = []
            print(f"   (Advanced strategy — skipping broad seed search; strategy does its own targeted vector search)")
        else:
            # BASIC strategy: broad vector search across all tables
            seed_nodes = self.vector_search(user_query, top_k=top_k, search_scope="all")
            print(f"   Found {len(seed_nodes)} relevant nodes")
            
            # Debug: Show what types of nodes were found
            if seed_nodes:
                law_count = sum(1 for n in seed_nodes if n.get("label") == "LawNode")
                case_count = sum(1 for n in seed_nodes if n.get("label") == "CaseNode")
                print(f"   (Law nodes: {law_count}, Case nodes: {case_count})")
            
            if not seed_nodes:
                return QueryResult(
                    query=user_query,
                    relevant_nodes=[],
                    graph_paths=[],
                    llm_response="No relevant nodes found in the knowledge graph.",
                    strategy_used=strategy.value,
                    exploration_stats={"error": "No seed nodes found"}
                )
        
        # Step 2: Apply selected strategy for graph traversal
        print(f"\n2. Applying {strategy.value.upper()} strategy...")
        graph_data = []
        strategy_nodes = []
        
        with self.driver.session() as session:
            if strategy == SearchStrategy.FIND_BEST_PATH:
                # Strategy: Find Best Path (v4 — precision-focused IRAC pathfinding)
                strategy_nodes, exploration_stats, paths_found = session.execute_read(
                    self.strategy_find_best_path,
                    seed_nodes,
                    user_query,
                    max_path_length=6,
                    top_k_paths=top_paths if top_paths is not None else 1,
                    top_k_start=5,
                    top_k_end=5
                )
                exploration_log = paths_found
                for node in strategy_nodes:
                    if node not in graph_data:
                        graph_data.append(node)
            
            elif strategy == SearchStrategy.ISSUE_HUB:
                # Strategy: Issue Hub (find Issue nodes, expand all connected IRAC nodes)
                strategy_nodes, exploration_stats, paths_found = session.execute_read(
                    self.strategy_issue_hub,
                    seed_nodes,
                    user_query,
                    top_k_issues=top_paths if top_paths is not None else 1
                )
                exploration_log = paths_found
                for node in strategy_nodes:
                    if node not in graph_data:
                        graph_data.append(node)
            
            elif strategy == SearchStrategy.REASONING_CHAIN:
                # Strategy: Reasoning Chain (Application-centric IRAC chain walking)
                strategy_nodes, exploration_stats, paths_found = session.execute_read(
                    self.strategy_reasoning_chain,
                    seed_nodes,
                    user_query,
                    top_k_apps=top_paths if top_paths is not None else 1
                )
                exploration_log = paths_found
                for node in strategy_nodes:
                    if node not in graph_data:
                        graph_data.append(node)

            elif strategy == SearchStrategy.FIND_SIMILAR_CASES:
                # Strategy: Find Similar Cases (cross-case via shared LawNodes)
                strategy_nodes, exploration_stats, paths_found = session.execute_read(
                    self.strategy_find_similar_cases,
                    seed_nodes,
                    user_query,
                    top_k_seeds=top_paths if top_paths is not None else 1
                )
                exploration_log = paths_found
                for node in strategy_nodes:
                    if node not in graph_data:
                        graph_data.append(node)

            elif strategy == SearchStrategy.FIND_FROM_LAW:
                # Strategy: Find From Law (LawNode-centric case discovery)
                strategy_nodes, exploration_stats, paths_found = session.execute_read(
                    self.strategy_find_from_law,
                    seed_nodes,
                    user_query,
                    top_k_laws=top_paths if top_paths is not None else 1
                )
                exploration_log = paths_found
                for node in strategy_nodes:
                    if node not in graph_data:
                        graph_data.append(node)

            elif strategy == SearchStrategy.LAW_TREE_EXPLORER:
                # Strategy: Law Tree Explorer (hierarchical LawNode traversal)
                strategy_nodes, exploration_stats, paths_found = session.execute_read(
                    self.strategy_law_tree_explorer,
                    seed_nodes,
                    user_query,
                    top_k_laws=top_paths if top_paths is not None else 1
                )
                exploration_log = paths_found
                for node in strategy_nodes:
                    if node not in graph_data:
                        graph_data.append(node)
            
            else:  # BASIC strategy (original)
                # For BASIC: Track seed nodes and their 2-hop neighborhoods as a graph structure
                # exploration_log will now be a list of dicts with structure info
                exploration_graph = []  # List of {node, parent, depth}
                
                print(f"   Exploring {min(5, len(seed_nodes))} seed nodes with {max_depth}-hop neighborhoods...\n")
                
                for seed_idx, node in enumerate(seed_nodes[:5]):
                    # Print seed node
                    print(f"   🌱 SEED {seed_idx + 1}:")
                    print(f"      Title: {node.get('title', 'Unknown')}")
                    print(f"      Type: {node.get('type', 'Unknown')}")
                    
                    # Add seed node (depth 0)
                    seed_info = {
                        "uuid": node["uuid"],
                        "title": node.get('title', 'Unknown'),
                        "type": node.get('type', 'Unknown'),
                        "parent_uuid": None,  # Seed has no parent
                        "depth": 0,
                        "seed_index": seed_idx
                    }
                    exploration_graph.append(seed_info)
                    
                    # Get 2-hop neighborhood
                    node_context = session.execute_read(
                        self.get_node_with_context,
                        node["uuid"],
                        max_depth
                    )
                    if node_context:
                        graph_data.append(node_context)
                        
                        # Separate neighbors by depth (1-hop vs 2-hop)
                        # Note: get_node_with_context returns all nodes within max_depth
                        # We'll display them as connected neighbors
                        connected_nodes = node_context.get('connected_nodes', [])
                        
                        if connected_nodes:
                            print(f"\n      📍 Connected Neighbors (within {max_depth} hops): {len(connected_nodes)} nodes")
                            
                            # Show first few neighbors
                            for i, conn in enumerate(connected_nodes[:5]):
                                conn_title = conn.get('title', 'Unknown')
                                conn_type = conn.get('type', 'Unknown')
                                print(f"         {i+1}. {conn_title} ({conn_type})")
                            
                            if len(connected_nodes) > 5:
                                print(f"         ... and {len(connected_nodes) - 5} more neighbors")
                        else:
                            print(f"\n      📍 No connected neighbors found")
                        
                        # Add all connected nodes with their relationship to seed
                        for conn in connected_nodes:
                            conn_info = {
                                "uuid": conn.get('uuid'),
                                "title": conn.get('title', 'Unknown'),
                                "type": conn.get('type', 'Unknown'),
                                "parent_uuid": node["uuid"],  # Connected to this seed
                                "depth": 1,  # 1-2 hops from seed
                                "seed_index": seed_idx
                            }
                            exploration_graph.append(conn_info)
                    
                    print()  # Blank line between seeds
                
                # Convert to simple list for backward compatibility
                exploration_log = [f"{n['title']} ({n['type']})" for n in exploration_graph]
                
                # Calculate total nodes
                total_seed_nodes = len([n for n in exploration_graph if n['depth'] == 0])
                total_neighbor_nodes = len([n for n in exploration_graph if n['depth'] > 0])
                
                exploration_stats = {
                    "strategy": "basic",
                    "seed_nodes": total_seed_nodes,
                    "neighbor_nodes": total_neighbor_nodes,
                    "nodes_with_context": len(graph_data),
                    "total_nodes_in_context": len(exploration_log),
                    "max_depth": max_depth,
                    "exploration_graph": exploration_graph,  # Store structured data
                    "note": "Shows all nodes fed to LLM: seed nodes + their 2-hop neighborhoods"
                }
                
                print(f"   ✅ Total nodes in context: {total_seed_nodes} seeds + {total_neighbor_nodes} neighbors = {len(exploration_log)} nodes")
        
        # Step 3: Find reasoning chains (if applicable)
        reasoning_chains = []
        if include_reasoning_chains:
            print("\n3. Finding reasoning chains...")
            with self.driver.session() as session:
                # Check both seed nodes and strategy nodes for case nodes
                all_nodes = seed_nodes + strategy_nodes
                for node in all_nodes[:3]:
                    if node.get("type") in ["fact", "rule", "issue", "interpretation", "application", "conclusion"]:
                        chains = session.execute_read(
                            self.find_reasoning_chain,
                            node["uuid"]
                        )
                        reasoning_chains.extend(chains)
            
            print(f"   Found {len(reasoning_chains)} reasoning chains")
        
        # Step 4: Format context
        print("\n4. Formatting graph context...")
        
        # For advanced strategies, only use strategy_nodes (they did their own
        # targeted vector search matching the frontend skeleton).  For BASIC,
        # include seed_nodes since that IS the retrieval step.
        if strategy in ADVANCED_STRATEGIES:
            all_context_nodes = strategy_nodes
        else:
            all_context_nodes = seed_nodes + strategy_nodes
        
        # For LLM context formatting, limit to avoid token overflow
        llm_context_nodes = all_context_nodes[:20]
        
        graph_context = self.format_graph_context(
            llm_context_nodes,
            graph_data,
            reasoning_chains if reasoning_chains else None
        )
        
        # Add strategy-specific context
        if strategy == SearchStrategy.FIND_BEST_PATH:
            graph_context += f"\n\n=== FIND-BEST-PATH (LLM-Selected Reasoning Paths) ===\n"
            graph_context += f"Query decomposed into {exploration_stats.get('start_nodes_identified', 0)} START and {exploration_stats.get('end_nodes_identified', 0)} END nodes.\n"
            graph_context += f"Found {exploration_stats.get('total_paths_found', 0)} paths, LLM selected {exploration_stats.get('paths_returned', 0)}.\n"
            graph_context += f"Total nodes: {exploration_stats.get('total_nodes', 0)}\n\n"
            if exploration_log:
                graph_context += "=== SELECTED REASONING PATHS ===\n\n"
                for i, path in enumerate(exploration_log, 1):
                    graph_context += f"Path {i} (Score: {path.get('score', 0):.2f}, Length: {path.get('length', 0)}):\n"
                    graph_context += f"  {path['path_string']}\n"
                    if path.get('path_details'):
                        for detail in path['path_details']:
                            graph_context += f"    • {detail['from_node']} --[{detail['relationship']}]--> {detail['to_node']}\n"
                            if detail.get('explanation'):
                                graph_context += f"      Explanation: {detail['explanation']}\n"
                    graph_context += "\n"
        
        elif strategy == SearchStrategy.ISSUE_HUB:
            graph_context += f"\n\n=== ISSUE-HUB (Issue-Centric IRAC Retrieval) ===\n"
            graph_context += f"Matched {exploration_stats.get('issues_matched', 0)} Issue hub(s).\n"
            graph_context += f"Retrieved: {exploration_stats.get('facts_found', 0)} facts, {exploration_stats.get('rules_found', 0)} rules, "
            graph_context += f"{exploration_stats.get('interpretations_found', 0)} interpretations, {exploration_stats.get('law_nodes_found', 0)} law nodes.\n"
            graph_context += f"Total nodes: {exploration_stats.get('total_nodes', 0)}\n\n"
            if exploration_log:
                graph_context += "=== ISSUE HUB EXPANSIONS ===\n\n"
                for i, path in enumerate(exploration_log, 1):
                    graph_context += f"Hub {i}: {path['path_string']}\n"
                    if path.get('path_details'):
                        for detail in path['path_details']:
                            graph_context += f"    • {detail['from_node']} --[{detail['relationship']}]--> {detail['to_node']}\n"
                    graph_context += "\n"
        
        elif strategy == SearchStrategy.REASONING_CHAIN:
            graph_context += f"\n\n=== REASONING-CHAIN (Application-Centric IRAC) ===\n"
            graph_context += f"Built {exploration_stats.get('chains_built', 0)} reasoning chain(s).\n"
            graph_context += f"Retrieved: {exploration_stats.get('facts_found', 0)} facts, {exploration_stats.get('rules_found', 0)} rules, "
            graph_context += f"{exploration_stats.get('issues_found', 0)} issues, {exploration_stats.get('interpretations_found', 0)} interpretations, "
            graph_context += f"{exploration_stats.get('applications_matched', 0)} applications, {exploration_stats.get('conclusions_found', 0)} conclusions.\n"
            graph_context += f"Total nodes: {exploration_stats.get('total_nodes', 0)}\n\n"
            if exploration_log:
                graph_context += "=== REASONING CHAINS ===\n\n"
                for i, path in enumerate(exploration_log, 1):
                    graph_context += f"Chain {i}: {path['path_string']}\n"
                    if path.get('path_details'):
                        for detail in path['path_details']:
                            graph_context += f"    • {detail['from_node']} --[{detail['relationship']}]--> {detail['to_node']}\n"
                    graph_context += "\n"

        elif strategy == SearchStrategy.LAW_TREE_EXPLORER:
            cases_found = exploration_stats.get('cases_found', [])
            graph_context += f"\n\n=== LAW-TREE-EXPLORER (Hierarchical LawNode Traversal) ===\n"
            graph_context += f"Target LawNodes: {exploration_stats.get('target_law_nodes', 0)}\n"
            graph_context += f"Law tree: {exploration_stats.get('tree_nodes_total', 0)} nodes "
            graph_context += f"({exploration_stats.get('ancestor_nodes', 0)} ancestors, "
            graph_context += f"{exploration_stats.get('sibling_nodes', 0)} siblings, "
            graph_context += f"{exploration_stats.get('descendant_nodes', 0)} descendants)\n"
            graph_context += f"Issues citing these laws: {exploration_stats.get('issues_found', 0)}\n"
            graph_context += f"Cases: {', '.join(cases_found) if cases_found else 'None'}\n"
            graph_context += f"Total nodes: {exploration_stats.get('total_nodes', 0)}\n\n"
            graph_context += "IMPORTANT: The context below shows a hierarchical law tree with the target provision, "
            graph_context += "its parent context (Chapter, Act), its siblings (same-parent cousins), "
            graph_context += "its children (sub-articles, paragraphs), "
            graph_context += "and the specific Issues from cases that cite each level of the hierarchy.\n\n"
            if exploration_log:
                graph_context += "=== LAW TREE PATHS ===\n\n"
                for i, path in enumerate(exploration_log, 1):
                    graph_context += f"Tree {i}: {path['path_string']}\n"
                    if path.get('path_details'):
                        for detail in path['path_details']:
                            category = f" [{detail.get('category', '')}]" if detail.get('category') else ""
                            explanation = f" ({detail.get('explanation', '')})" if detail.get('explanation') else ""
                            graph_context += f"    • {detail['from_node']} --[{detail['relationship']}]--> {detail['to_node']}{category}{explanation}\n"
                    graph_context += "\n"

        elif strategy == SearchStrategy.FIND_FROM_LAW:
            cases_found = exploration_stats.get('cases_found', [])
            graph_context += f"\n\n=== FIND-FROM-LAW (LawNode → Cases) ===\n"
            graph_context += f"LawNodes found: {exploration_stats.get('law_nodes_found', 0)}\n"
            graph_context += f"Cases citing these laws: {', '.join(cases_found) if cases_found else 'None'}\n"
            graph_context += f"Rules referencing: {exploration_stats.get('rules_referencing', 0)}\n"
            graph_context += f"Total IRAC nodes: {exploration_stats.get('total_irac_nodes', 0)}\n"
            graph_context += f"Total nodes: {exploration_stats.get('total_nodes', 0)}\n\n"
            graph_context += "IMPORTANT: The context below contains cases that cite the queried legal provision. "
            graph_context += "Analyze how each case interprets and applies this law.\n\n"
            if exploration_log:
                graph_context += "=== LAW → CASE BRIDGES ===\n\n"
                for i, path in enumerate(exploration_log, 1):
                    graph_context += f"Bridge {i}: {path['path_string']}\n"
                    if path.get('path_details'):
                        for detail in path['path_details']:
                            category = f" [{detail.get('category', '')}]" if detail.get('category') else ""
                            graph_context += f"    • {detail['from_node']} --[{detail['relationship']}]--> {detail['to_node']}{category}\n"
                    graph_context += "\n"

        elif strategy == SearchStrategy.FIND_SIMILAR_CASES:
            cases_found = exploration_stats.get('cases_found', [])
            graph_context += f"\n\n=== FIND-SIMILAR-CASES (Case-Master Frequency + LawNode Bridge) ===\n"
            graph_context += f"Cases involved: {', '.join(cases_found) if cases_found else 'Unknown'}\n"
            graph_context += f"Source cases: {exploration_stats.get('source_cases', 0)}, "
            graph_context += f"Target cases: {exploration_stats.get('target_cases', 0)}\n"
            graph_context += f"Shared LawNodes: {exploration_stats.get('law_nodes_found', 0)}\n"
            graph_context += f"Source IRAC nodes: {exploration_stats.get('source_irac_nodes', 0)}, "
            graph_context += f"Target IRAC nodes: {exploration_stats.get('target_irac_nodes', 0)}\n"
            graph_context += f"Total nodes: {exploration_stats.get('total_nodes', 0)}\n\n"
            graph_context += "IMPORTANT: The context below contains nodes from MULTIPLE cases that cite "
            graph_context += "the same legal provisions. Compare how different cases interpret and apply "
            graph_context += "the same laws. Identify similarities and differences in legal reasoning.\n\n"
            if exploration_log:
                graph_context += "=== CROSS-CASE BRIDGES ===\n\n"
                for i, path in enumerate(exploration_log, 1):
                    graph_context += f"Bridge {i}: {path['path_string']}\n"
                    if path.get('path_details'):
                        for detail in path['path_details']:
                            category = f" [{detail.get('category', '')}]" if detail.get('category') else ""
                            graph_context += f"    • {detail['from_node']} --[{detail['relationship']}]--> {detail['to_node']}{category}\n"
                    graph_context += "\n"

        
        # Step 5: Query LLM
        print("\n5. Querying LLM with graph context...")
        llm_response = self.query_with_llm(user_query, graph_context)
        
        PATH_DICT_STRATEGIES = {
            SearchStrategy.FIND_BEST_PATH,
            SearchStrategy.ISSUE_HUB,
            SearchStrategy.REASONING_CHAIN,
            SearchStrategy.FIND_SIMILAR_CASES,
            SearchStrategy.FIND_FROM_LAW,
            SearchStrategy.LAW_TREE_EXPLORER,
        }

        # Format exploration path - handle both string lists and path dictionaries
        if strategy in PATH_DICT_STRATEGIES and exploration_log and isinstance(exploration_log[0], dict):
            # Path-based strategies: exploration_log contains path dictionaries
            exploration_path = "\n".join([f"   Path {i}: {p['path_string']}" for i, p in enumerate(exploration_log, 1)])
        else:
            # For other strategies, exploration_log contains strings
            exploration_path = " -> ".join(exploration_log) if exploration_log else "No nodes explored"
        
        print(f"\n{'='*70}")
        print("QUERY COMPLETE")
        print(f"{'='*70}")
        
        if strategy in PATH_DICT_STRATEGIES and exploration_log and isinstance(exploration_log[0], dict):
            print(f"\n🔍 Paths Found ({len(exploration_log)} total):")
            for i, path in enumerate(exploration_log[:5], 1):  # Show first 5 paths
                print(f"\n   Path {i}:")
                print(f"   {path['path_string']}")
            if len(exploration_log) > 5:
                print(f"\n   ... and {len(exploration_log) - 5} more paths")
        else:
            print(f"\n🔍 Exploration Path:")
            print(f"   {exploration_path}")
        print()
        
        # Build result — include ALL context nodes (not capped)
        # Dedup by uuid to avoid double-counting seed + strategy overlap
        seen_uuids = set()
        relevant_nodes = []
        for n in all_context_nodes:
            if n["uuid"] not in seen_uuids:
                seen_uuids.add(n["uuid"])
                relevant_nodes.append(
                    GraphNode(
                        uuid=n["uuid"],
                        title=n["title"],
                        content=n["content"],
                        node_type=n["type"],
                        label="LawNode" if n.get("type") in ["Act", "Chapter", "Section", "Article", "Directive", "Case Law", "National Law", "Guidance", "Other"] else "CaseNode"
                    )
                )
        
        graph_paths = [
            GraphPath(
                nodes=[
                    GraphNode(
                        uuid=node["uuid"],
                        title=node["title"],
                        content=node["content"],
                        node_type=node["type"],
                        label=node["label"]
                    )
                    for node in chain["nodes"]
                ],
                relationships=[
                    r["type"] if isinstance(r, dict) else r
                    for r in chain["relationships"]
                ]
            )
            for chain in reasoning_chains
        ]
        
        exploration_log_strings = exploration_log
        if strategy in PATH_DICT_STRATEGIES and exploration_log and isinstance(exploration_log[0], dict):
            # Include both path summaries AND individual node titles for ID extraction
            exploration_log_strings = [p['path_string'] for p in exploration_log]
            # Also add individual node IDs from strategy_nodes so backtest can find them
            for n in strategy_nodes:
                node_title = n.get("title", "")
                if node_title:
                    exploration_log_strings.append(f"{node_title} ({n.get('type', '')})")
        
        # Preserve raw path dicts (with path_details) for the frontend
        # expanded graph view.  Only for path-dict strategies.
        raw_path_dicts = []
        if strategy in PATH_DICT_STRATEGIES and exploration_log and isinstance(exploration_log[0], dict):
            raw_path_dicts = exploration_log

        return QueryResult(
            query=user_query,
            relevant_nodes=relevant_nodes,
            graph_paths=graph_paths,
            llm_response=llm_response,
            strategy_used=strategy.value,
            exploration_stats=exploration_stats,
            exploration_path=exploration_path,
            exploration_log=exploration_log_strings,
            raw_paths=raw_path_dicts,
        )

