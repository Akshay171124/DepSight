import streamlit as st
import streamlit.components.v1 as components
import tempfile
import shutil
import os
import sys
import subprocess
from pathlib import Path
import zipfile
import json
import traceback
from typing import Optional, Dict, List, Any
import networkx as nx
import pandas as pd

# Add parent directory to path to import src modules
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Import your modules with correct class names
try:
    from src.parser.ast_parser import ImportExtractor
    from src.parser.resolver import ModuleResolver
    from src.parser.chunker import StructureAwareChunker, CodeChunk
    from src.graph.builder import DependencyGraphBuilder
    from src.graph.analyzer import CycleAnalyzer, CycleInfo, SeverityLevel
    from src.scoring.severity import SeverityScorer
    from src.visualization.graph_viz import DependencyVisualizer
    from src.explainer.generator import CycleExplainer
    from src.llm.factory import get_llm
    from src.knowledge.loader import PatternLoader
    from src.rag.dual_kb import DualKnowledgeRAG, RAGContext, create_rag_with_persistent_db
    from src.chat import CodebaseChat
    from src.fixer import AutoFixer, FixStrategy
except ImportError as e:
    st.error(f"⚠️ Import error: {e}")
    st.info("Make sure you're running from the project root: `streamlit run src/web/app.py`")
    st.stop()

# Page config
st.set_page_config(
    page_title="Circular Dependency Detective",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main { padding-top: 2rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
    .cycle-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    .severity-critical { color: #ff4444; font-weight: bold; }
    .severity-high { color: #ff8800; font-weight: bold; }
    .severity-medium { color: #ffaa00; }
    .severity-low { color: #00aa00; }
    .metric-container {
        background: #f7f7f7;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
    .code-block {
        background: #1e1e1e;
        color: #d4d4d4;
        padding: 1rem;
        border-radius: 5px;
        font-family: 'Courier New', monospace;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None
if 'current_project' not in st.session_state:
    st.session_state.current_project = None
if 'graph_data' not in st.session_state:
    st.session_state.graph_data = None
if 'viz_html' not in st.session_state:
    st.session_state.viz_html = None
if 'viz_graph_hash' not in st.session_state:
    st.session_state.viz_graph_hash = None
if 'viz_path' not in st.session_state:
    st.session_state.viz_path = None
if 'github_url' not in st.session_state:
    st.session_state.github_url = None

# Header
col1, col2 = st.columns([3, 1])
with col1:
    st.title("🔄 Circular Dependency Detective")
    st.markdown("**Detect and fix circular dependencies** using Tarjan's SCC algorithm + LLM-powered explanations")
with col2:
    if st.session_state.current_project:
        st.info(f"📁 Current: {st.session_state.current_project}")

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # LLM Settings (Ollama is the only backend)
    st.subheader("🤖 LLM Settings")
    st.session_state.llm_model = st.text_input(
        "Ollama model",
        value=os.getenv("OLLAMA_MODEL", "codellama:13b"),
        help="Used by Fix Suggestions and the AI Assistant. "
             "Re-initialize the AI Assistant after changing it."
    )
    
    st.divider()
    
    # Analysis Settings
    st.subheader("🔍 Analysis Settings")
    st.session_state.include_tests = st.checkbox(
        "Include Test Files",
        value=False,
        help="Include test files (test_*.py, *_test.py, conftest.py) and "
             "tests/ or test/ directories. Applies to the next analysis."
    )
    
    st.divider()
    
    # Quick Stats
    if st.session_state.analysis_results:
        st.subheader("📊 Quick Stats")
        results = st.session_state.analysis_results
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Cycles", results.get('total_cycles', 0))
            st.metric("Files Analyzed", results.get('files_analyzed', 0))
        with col2:
            st.metric("Critical Issues", results.get('critical_issues', 0))
            st.metric("Modules Affected", results.get('modules_affected', 0))

# Sample repositories for quick testing
SAMPLE_REPOS = {
    "Django (Complex)": "https://github.com/django/django",
    "FastAPI (Medium)": "https://github.com/tiangolo/fastapi",
    "Flask (Simple)": "https://github.com/pallets/flask",
    "Requests (Clean)": "https://github.com/psf/requests",
}

# Define all functions before they're used
def analyze_directory(project_path: Path, progress_bar=None):
    """Main analysis function that calls your modules"""
    
    if not progress_bar:
        progress_bar = st.progress(0)
    
    # Store the project path for chat initialization
    st.session_state.project_path = project_path
    
    # Clear old visualization when starting new analysis
    st.session_state.viz_html = None
    st.session_state.viz_graph_hash = None
    st.session_state.viz_path = None
    st.session_state.viz_show_all_deps_stored = None
    st.session_state.viz_highlight_cycles_only_stored = None
    
    try:
        # Step 1: Build dependency graph
        progress_bar.progress(20, text="Building dependency graph...")
        
        builder = DependencyGraphBuilder(
            project_path,
            exclude_tests=not st.session_state.get('include_tests', False),
        )
        graph = builder.build()  # build() returns the graph directly
        
        if graph.number_of_nodes() == 0:
            st.warning("No Python files found or could not build dependency graph!")
            return
        
        # Step 2: Detect cycles
        progress_bar.progress(40, text="Detecting circular dependencies...")
        
        analyzer = CycleAnalyzer(graph)
        cycles = analyzer.find_all_cycles()  # Returns list of CycleInfo objects
        
        if not cycles:
            st.success("✅ No circular dependencies found! Your code is clean.")
            st.session_state.analysis_results = {
                'total_cycles': 0,
                'files_analyzed': graph.number_of_nodes(),
                'cycles': [],
                'graph': graph
            }
            return
        
        # Step 3: Score severity
        progress_bar.progress(60, text="Calculating severity scores...")
        
        scorer = SeverityScorer(graph)
        severity_scores = scorer.score_all_cycles(cycles)  # Returns dict[cycle_id, SeverityScore]
        
        # Combine cycle info with severity scores
        scored_cycles = []
        for cycle in cycles:
            severity_score = severity_scores[cycle.cycle_id]
            scored_cycles.append({
                'cycle_id': cycle.cycle_id,
                'modules': cycle.files,
                'chain': cycle.chain,
                'severity': severity_score.numeric_score,
                'severity_level': severity_score.overall.value,
                'size': cycle.length,
                'has_type_checking_only': cycle.has_type_checking_only,
                'has_local_imports': cycle.has_local_imports,
                'coupling_density': cycle.coupling_density,
                'centrality_score': cycle.centrality_score,
                'priority_rank': severity_score.priority_rank,
                'estimated_effort': severity_score.estimated_effort,
                'edge_details': cycle.edge_details
            })
        
        # Sort by severity
        scored_cycles.sort(key=lambda x: -x['severity'])
        
        # Step 4: Generate explanations (if enabled and modules exist)
        # Comment out for now since we don't have these modules yet
        # if st.session_state.get('enable_llm', True):
        #     progress_bar.progress(85, text="Generating LLM explanations...")
        #     try:
        #         generator = ExplanationGenerator(llm_config={})
        #         for cycle_data in scored_cycles[:5]:
        #             explanation = generator.generate(cycle=cycle_data['modules'])
        #             cycle_data['explanation'] = explanation.get('explanation', '')
        #             cycle_data['suggestions'] = explanation.get('suggestions', [])
        #     except Exception as e:
        #         st.warning(f"Could not generate LLM explanations: {e}")
        
        # Step 5: Store results
        progress_bar.progress(100, text="Analysis complete!")
        
        critical_count = sum(1 for c in scored_cycles if c['severity'] >= 75)
        affected_modules = set()
        for cycle in scored_cycles:
            affected_modules.update(cycle['modules'])
        
        st.session_state.analysis_results = {
            'total_cycles': len(cycles),
            'files_analyzed': graph.number_of_nodes(),
            'critical_issues': critical_count,
            'modules_affected': len(affected_modules),
            'cycles': scored_cycles,
            'graph': graph,
            'raw_cycles': cycles  # Store original CycleInfo objects
        }
        
        st.session_state.graph_data = graph
        
        # Show summary
        st.success(f"""
        ✅ **Analysis Complete!**
        - **Files analyzed:** {graph.number_of_nodes()}
        - **Circular dependencies found:** {len(cycles)}
        - **Critical issues:** {critical_count}
        - **Affected modules:** {len(affected_modules)}
        """)
        
        st.info("💡 Switch to the **Analysis** tab to see detailed results")
        
    except Exception as e:
        st.error(f"Analysis failed: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
    finally:
        if progress_bar:
            progress_bar.empty()

def analyze_github_repo(repo_url: str, branch: str = "main", depth: int = 1):
    """Clone and analyze a GitHub repository"""
    progress = st.progress(0, text="Initializing...")
    
    try:
        # Use persistent session directory instead of TemporaryDirectory
        session_id = st.session_state.get('session_id', id(st.session_state))
        st.session_state.session_id = session_id
        
        # Create persistent directory for this session
        persistent_dir = Path(tempfile.gettempdir()) / "cdd_sessions" / f"session_{session_id}"
        persistent_dir.mkdir(parents=True, exist_ok=True)
        
        # Use a unique directory name for each clone to avoid conflicts
        import time
        repo_name = f"repo_{int(time.time() * 1000)}"  # Use milliseconds for uniqueness
        repo_path = persistent_dir / repo_name
        
        # Clean up old repo directories (keep only the most recent few)
        repo_dirs = sorted(
            [d for d in persistent_dir.iterdir() if d.is_dir() and d.name.startswith("repo")],
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )
        # Keep only the 3 most recent, delete older ones
        for old_repo in repo_dirs[3:]:
            try:
                shutil.rmtree(old_repo, ignore_errors=True)
            except Exception:
                pass  # Ignore cleanup errors
        
        # Clone repository
        progress.progress(20, text=f"Cloning repository from {repo_url}...")
        
        result = subprocess.run(
            ["git", "clone", "--depth", str(depth), "--branch", branch, repo_url, str(repo_path)],
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode != 0:
            st.error(f"Git clone failed: {result.stderr}")
            return
        
        progress.progress(40, text="Repository cloned, starting analysis...")
        
        # Analyze - this will store project_path in session state
        st.session_state.current_project = repo_url.split('/')[-1]
        analyze_directory(repo_path, progress_bar=progress)
            
    except subprocess.TimeoutExpired:
        st.error("⏱️ Clone timeout. Try a smaller repository or increase timeout.")
    except Exception as e:
        st.error(f"Error: {str(e)}")
    finally:
        progress.empty()

def analyze_uploaded_file(uploaded_file):
    """Analyze uploaded file or archive"""
    progress = st.progress(0, text="Processing upload...")
    
    try:
        # Use persistent session directory instead of TemporaryDirectory
        session_id = st.session_state.get('session_id', id(st.session_state))
        st.session_state.session_id = session_id
        
        # Create persistent directory for this session
        persistent_dir = Path(tempfile.gettempdir()) / "cdd_sessions" / f"session_{session_id}"
        persistent_dir.mkdir(parents=True, exist_ok=True)
        
        # Clean up old project directories in this session
        for old_dir in persistent_dir.iterdir():
            if old_dir.is_dir():
                shutil.rmtree(old_dir, ignore_errors=True)
        
        tmppath = persistent_dir / "upload"
        tmppath.mkdir(exist_ok=True)
        
        if uploaded_file.name.endswith('.zip'):
            progress.progress(20, text="Extracting archive...")
            
            # Save and extract zip
            zip_path = tmppath / uploaded_file.name
            with open(zip_path, 'wb') as f:
                f.write(uploaded_file.getbuffer())
            
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(tmppath / "extracted")
            
            project_path = tmppath / "extracted"
            
            # Find Python files to determine root
            py_files = list(project_path.rglob("*.py"))
            if py_files:
                # Find common root
                common_parent = Path(os.path.commonpath([str(f.parent) for f in py_files]))
                project_path = common_parent
        else:
            # Single Python file
            progress.progress(20, text="Processing Python file...")
            file_path = tmppath / uploaded_file.name
            with open(file_path, 'wb') as f:
                f.write(uploaded_file.getbuffer())
            project_path = tmppath
        
        st.session_state.current_project = uploaded_file.name
        progress.progress(40, text="Starting analysis...")
        analyze_directory(project_path, progress_bar=progress)
            
    except Exception as e:
        st.error(f"Error processing upload: {str(e)}")
    finally:
        progress.empty()

# Define helper function before it's used
def process_chat_message(user_input: str):
    """Process a chat message and update the conversation."""
    
    # Add user message to history
    st.session_state.chat_history.append({
        'role': 'user',
        'content': user_input
    })
    
    # Get response from chat system
    with st.spinner("Thinking..."):
        try:
            # Get response from CodebaseChat
            response = st.session_state.chat_instance.ask_sync(user_input)
            
            # Add assistant message to history
            assistant_message = {
                'role': 'assistant',
                'content': response
            }
            
            # Check if response contains code blocks
            if "```python" in response:
                # Extract code blocks
                import re
                code_blocks = re.findall(r'```python\n(.*?)\n```', response, re.DOTALL)
                if code_blocks:
                    assistant_message['code'] = code_blocks[0]
            
            st.session_state.chat_history.append(assistant_message)
            st.rerun()
            
        except Exception as e:
            st.error(f"Error getting response: {type(e).__name__}: {e}")
            st.info("Make sure Ollama is running: `ollama serve`")
            
            # Add error message to chat
            st.session_state.chat_history.append({
                'role': 'assistant',
                'content': f"I encountered an error: {type(e).__name__}: {e}. Please make sure Ollama is running with `ollama serve` command."
            })
            st.rerun()

# Main content tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📥 Input", 
    "🔍 Analysis", 
    "📊 Visualization", 
    "🔧 Fix Suggestions",
    "💬 AI Assistant"
])

# Tab 1: Input
with tab1:
    st.header("Select Input Source")
    
    input_method = st.radio(
        "Choose input method:",
        ["GitHub Repository", "Upload Files", "Local Directory", "Use Test Fixtures"],
        horizontal=True
    )
    
    if input_method == "GitHub Repository":
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Sample repo dropdown
            selected_sample = st.selectbox(
                "Quick select a sample repository:",
                ["Custom..."] + list(SAMPLE_REPOS.keys())
            )
            
            if selected_sample == "Custom...":
                repo_url = st.text_input(
                    "Enter GitHub repository URL:",
                    placeholder="https://github.com/username/repository"
                )
            else:
                repo_url = SAMPLE_REPOS[selected_sample]
                st.info(f"Selected: {repo_url}")
            
            # Store GitHub URL for clickable citations
            if repo_url:
                st.session_state.github_url = repo_url.rstrip('.git')
        
        with col2:
            st.markdown("### Options")
            branch = st.text_input("Branch", value="main")
            depth = st.number_input("Clone depth", value=1, min_value=1)
        
        if st.button("🚀 Analyze Repository", type="primary", disabled=not repo_url):
            analyze_github_repo(repo_url, branch, depth)
    
    elif input_method == "Upload Files":
        uploaded_file = st.file_uploader(
            "Upload Python files or ZIP archive",
            type=['py', 'zip'],
            accept_multiple_files=False,
            help="Upload individual .py files or a .zip archive"
        )
        
        if uploaded_file:
            st.info(f"📄 Uploaded: {uploaded_file.name} ({uploaded_file.size // 1024} KB)")
            
            if st.button("🔍 Analyze Upload", type="primary"):
                analyze_uploaded_file(uploaded_file)
    
    elif input_method == "Local Directory":
        local_path = st.text_input(
            "Enter local directory path:",
            placeholder="/path/to/your/python/project"
        )
        
        if st.button("📂 Analyze Directory", type="primary", disabled=not local_path):
            if os.path.exists(local_path):
                analyze_directory(Path(local_path))
            else:
                st.error(f"Path does not exist: {local_path}")
    
    else:  # Use Test Fixtures
        st.info("📁 Using test fixtures from `tests/fixtures/`")
        
        fixture_dir = Path(__file__).parent.parent.parent / "tests" / "fixtures"
        if fixture_dir.exists():
            fixtures = [d.name for d in fixture_dir.iterdir() if d.is_dir()]
            
            selected_fixture = st.selectbox("Select test fixture:", fixtures)
            
            if st.button("🧪 Analyze Fixture", type="primary"):
                analyze_directory(fixture_dir / selected_fixture)
        else:
            st.error("Test fixtures directory not found!")

def analyze_github_repo(repo_url: str, branch: str = "main", depth: int = 1):
    """Clone and analyze a GitHub repository"""
    progress = st.progress(0, text="Initializing...")
    
    try:
        # Use persistent session directory instead of TemporaryDirectory
        session_id = st.session_state.get('session_id', id(st.session_state))
        st.session_state.session_id = session_id
        
        # Create persistent directory for this session
        persistent_dir = Path(tempfile.gettempdir()) / "cdd_sessions" / f"session_{session_id}"
        persistent_dir.mkdir(parents=True, exist_ok=True)
        
        # Use a unique directory name for each clone to avoid conflicts
        import time
        repo_name = f"repo_{int(time.time() * 1000)}"  # Use milliseconds for uniqueness
        repo_path = persistent_dir / repo_name
        
        # Clean up old repo directories (keep only the most recent few)
        repo_dirs = sorted(
            [d for d in persistent_dir.iterdir() if d.is_dir() and d.name.startswith("repo")],
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )
        # Keep only the 3 most recent, delete older ones
        for old_repo in repo_dirs[3:]:
            try:
                shutil.rmtree(old_repo, ignore_errors=True)
            except Exception:
                pass  # Ignore cleanup errors
        
        # Clone repository
        progress.progress(20, text=f"Cloning repository from {repo_url}...")
        
        result = subprocess.run(
            ["git", "clone", "--depth", str(depth), "--branch", branch, repo_url, str(repo_path)],
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode != 0:
            st.error(f"Git clone failed: {result.stderr}")
            return
        
        progress.progress(40, text="Repository cloned, starting analysis...")
        
        # Analyze - this will store project_path in session state
        st.session_state.current_project = repo_url.split('/')[-1]
        analyze_directory(repo_path, progress_bar=progress)
            
    except subprocess.TimeoutExpired:
        st.error("⏱️ Clone timeout. Try a smaller repository or increase timeout.")
    except Exception as e:
        st.error(f"Error: {str(e)}")
    finally:
        progress.empty()

def analyze_uploaded_file(uploaded_file):
    """Analyze uploaded file or archive"""
    progress = st.progress(0, text="Processing upload...")
    
    try:
        # Use persistent session directory instead of TemporaryDirectory
        session_id = st.session_state.get('session_id', id(st.session_state))
        st.session_state.session_id = session_id
        
        # Create persistent directory for this session
        persistent_dir = Path(tempfile.gettempdir()) / "cdd_sessions" / f"session_{session_id}"
        persistent_dir.mkdir(parents=True, exist_ok=True)
        
        # Clean up old project directories in this session
        for old_dir in persistent_dir.iterdir():
            if old_dir.is_dir():
                shutil.rmtree(old_dir, ignore_errors=True)
        
        tmppath = persistent_dir / "upload"
        tmppath.mkdir(exist_ok=True)
        
        if uploaded_file.name.endswith('.zip'):
            progress.progress(20, text="Extracting archive...")
            
            # Save and extract zip
            zip_path = tmppath / uploaded_file.name
            with open(zip_path, 'wb') as f:
                f.write(uploaded_file.getbuffer())
            
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(tmppath / "extracted")
            
            project_path = tmppath / "extracted"
            
            # Find Python files to determine root
            py_files = list(project_path.rglob("*.py"))
            if py_files:
                # Find common root
                common_parent = Path(os.path.commonpath([str(f.parent) for f in py_files]))
                project_path = common_parent
        else:
            # Single Python file
            progress.progress(20, text="Processing Python file...")
            file_path = tmppath / uploaded_file.name
            with open(file_path, 'wb') as f:
                f.write(uploaded_file.getbuffer())
            project_path = tmppath
        
        st.session_state.current_project = uploaded_file.name
        progress.progress(40, text="Starting analysis...")
        analyze_directory(project_path, progress_bar=progress)
            
    except Exception as e:
        st.error(f"Error processing upload: {str(e)}")
    finally:
        progress.empty()

def analyze_directory(project_path: Path, progress_bar=None):
    """Main analysis function that calls your modules"""
    
    if not progress_bar:
        progress_bar = st.progress(0)
    
    try:
        # Step 1: Build dependency graph
        progress_bar.progress(20, text="Building dependency graph...")
        
        builder = DependencyGraphBuilder(
            project_path,
            exclude_tests=not st.session_state.get('include_tests', False),
        )
        graph = builder.build()  # build() returns the graph directly
        
        if graph.number_of_nodes() == 0:
            st.warning("No Python files found or could not build dependency graph!")
            return
        
        # Step 2: Detect cycles
        progress_bar.progress(40, text="Detecting circular dependencies...")
        
        analyzer = CycleAnalyzer(graph)
        cycles = analyzer.find_all_cycles()  # Returns list of CycleInfo objects
        
        if not cycles:
            st.success("✅ No circular dependencies found! Your code is clean.")
            st.session_state.analysis_results = {
                'total_cycles': 0,
                'files_analyzed': graph.number_of_nodes(),
                'cycles': [],
                'graph': graph
            }
            return
        
        # Step 3: Score severity
        progress_bar.progress(60, text="Calculating severity scores...")
        
        scorer = SeverityScorer(graph)
        severity_scores = scorer.score_all_cycles(cycles)  # Returns dict[cycle_id, SeverityScore]
        
        # Combine cycle info with severity scores
        scored_cycles = []
        for cycle in cycles:
            severity_score = severity_scores[cycle.cycle_id]
            scored_cycles.append({
                'cycle_id': cycle.cycle_id,
                'modules': cycle.files,
                'chain': cycle.chain,
                'severity': severity_score.numeric_score,
                'severity_level': severity_score.overall.value,
                'size': cycle.length,
                'has_type_checking_only': cycle.has_type_checking_only,
                'has_local_imports': cycle.has_local_imports,
                'coupling_density': cycle.coupling_density,
                'centrality_score': cycle.centrality_score,
                'priority_rank': severity_score.priority_rank,
                'estimated_effort': severity_score.estimated_effort,
                'edge_details': cycle.edge_details
            })
        
        # Sort by severity
        scored_cycles.sort(key=lambda x: -x['severity'])
        
        # Step 4: Generate explanations (if enabled and modules exist)
        # Comment out for now since we don't have these modules yet
        # if st.session_state.get('enable_llm', True):
        #     progress_bar.progress(85, text="Generating LLM explanations...")
        #     try:
        #         generator = ExplanationGenerator(llm_config={})
        #         for cycle_data in scored_cycles[:5]:
        #             explanation = generator.generate(cycle=cycle_data['modules'])
        #             cycle_data['explanation'] = explanation.get('explanation', '')
        #             cycle_data['suggestions'] = explanation.get('suggestions', [])
        #     except Exception as e:
        #         st.warning(f"Could not generate LLM explanations: {e}")
        
        # Step 5: Store results
        progress_bar.progress(100, text="Analysis complete!")
        
        critical_count = sum(1 for c in scored_cycles if c['severity'] >= 75)
        affected_modules = set()
        for cycle in scored_cycles:
            affected_modules.update(cycle['modules'])
        
        st.session_state.analysis_results = {
            'total_cycles': len(cycles),
            'files_analyzed': graph.number_of_nodes(),
            'critical_issues': critical_count,
            'modules_affected': len(affected_modules),
            'cycles': scored_cycles,
            'graph': graph,
            'raw_cycles': cycles  # Store original CycleInfo objects
        }
        
        st.session_state.graph_data = graph
        
        # Show summary
        st.success(f"""
        ✅ **Analysis Complete!**
        - **Files analyzed:** {graph.number_of_nodes()}
        - **Circular dependencies found:** {len(cycles)}
        - **Critical issues:** {critical_count}
        - **Affected modules:** {len(affected_modules)}
        """)
        
        st.info("💡 Switch to the **Analysis** tab to see detailed results")
        
    except Exception as e:
        st.error(f"Analysis failed: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
    finally:
        if progress_bar:
            progress_bar.empty()

# Tab 2: Analysis Results
with tab2:
    st.header("🔍 Circular Dependencies Analysis")
    
    if not st.session_state.analysis_results:
        st.info("👈 Please analyze a project first using the Input tab")
    else:
        results = st.session_state.analysis_results
        
        if results['total_cycles'] == 0:
            st.success("🎉 No circular dependencies detected!")
        else:
            # Filters
            col1, col2, col3 = st.columns(3)
            
            with col1:
                severity_filter = st.slider(
                    "Minimum Severity",
                    min_value=0,
                    max_value=100,
                    value=0,
                    step=5,
                    help="Severity score from 0 to 100"
                )
            
            with col2:
                size_filter = st.slider(
                    "Minimum Cycle Size",
                    min_value=2,
                    max_value=10,
                    value=2
                )
            
            with col3:
                sort_by = st.selectbox(
                    "Sort by",
                    ["Severity", "Size", "Module Count"]
                )
            
            # Filter cycles
            filtered_cycles = [
                c for c in results['cycles']
                if c['severity'] >= severity_filter and c['size'] >= size_filter
            ]
            
            # Sort cycles
            if sort_by == "Severity":
                filtered_cycles.sort(key=lambda x: x['severity'], reverse=True)
            elif sort_by == "Size":
                filtered_cycles.sort(key=lambda x: x['size'], reverse=True)
            
            st.subheader(f"Found {len(filtered_cycles)} cycles matching filters")
            
            # Add methodology explanation with citations
            with st.expander("ℹ️ How are circular dependencies detected and scored?"):
                st.markdown("### Detection Methodology")
                if st.session_state.github_url:
                    st.markdown(f"""
                    **Algorithm:** [Tarjan's Strongly Connected Components (SCC)]({st.session_state.github_url}/blob/main/src/graph/analyzer.py)
                    - Guarantees 100% cycle detection
                    - Finds all circular dependencies in O(V+E) time
                    - Implementation: `src/graph/analyzer.py`
                    
                    **Severity Scoring:** [Multi-factor Severity Calculator]({st.session_state.github_url}/blob/main/src/scoring/severity.py)
                    - Cycle length (how many files involved)
                    - Coupling density (how tightly connected)
                    - Node importance (centrality metrics)
                    - Implementation: `src/scoring/severity.py`
                    
                    **Pattern Matching:** [Refactoring Patterns]({st.session_state.github_url}/tree/main/knowledge_base/patterns)
                    - 4 documented refactoring patterns
                    - YAML-based pattern definitions
                    - Location: `knowledge_base/patterns/`
                    """)
                else:
                    st.markdown("""
                    **Algorithm:** Tarjan's Strongly Connected Components (SCC)
                    - Implementation: `src/graph/analyzer.py`
                    
                    **Severity Scoring:** Multi-factor Severity Calculator
                    - Implementation: `src/scoring/severity.py`
                    
                    **Pattern Matching:** Refactoring Patterns
                    - Location: `knowledge_base/patterns/`
                    """)
            
            # Display cycles
            for i, cycle in enumerate(filtered_cycles, 1):
                severity = cycle['severity']  # 0-100 score from SeverityScorer
                level = cycle['severity_level']  # scorer's level for that score
                
                # Determine severity class
                severity_class, emoji = {
                    "critical": ("severity-critical", "🔴"),
                    "high": ("severity-high", "🟠"),
                    "medium": ("severity-medium", "🟡"),
                }.get(level, ("severity-low", "🟢"))
                
                with st.expander(
                    f"{emoji} **Cycle {i}** | Severity: {severity:.1f}/100 | Size: {cycle['size']} modules",
                    expanded=(i <= 3)  # Expand first 3
                ):
                    # Problem Type with Citation
                    st.markdown("**🔍 Problem Type:**")
                    if cycle['size'] == 1:
                        problem_type = "**Self-Cycle** (Module imports itself)"
                    elif cycle['size'] == 2:
                        problem_type = "**Direct Circular Dependency** (A → B → A)"
                    else:
                        problem_type = f"**Indirect Circular Dependency** (Chain of {cycle['size']} modules)"
                    
                    # Add citation to methodology
                    if st.session_state.github_url:
                        algo_url = f"{st.session_state.github_url}/blob/main/src/graph/analyzer.py"
                        severity_url = f"{st.session_state.github_url}/blob/main/src/scoring/severity.py"
                        st.markdown(f"{problem_type}")
                        st.markdown(f"📚 Detected using [Tarjan's SCC Algorithm]({algo_url}) | Scored by [Severity Calculator]({severity_url})")
                    else:
                        st.markdown(f"{problem_type}")
                        st.markdown(f"📚 Detection: `src/graph/analyzer.py` | Scoring: `src/scoring/severity.py`")
                    
                    # Cycle path
                    st.markdown("**📦 Module Path:**")
                    cycle_path = " → ".join(cycle['modules']) + " → " + cycle['modules'][0]
                    st.code(cycle_path, language="text")
                    
                    # Metrics row
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Severity", f"{severity}/100")
                    with col2:
                        st.metric("Modules", cycle['size'])
                    with col3:
                        st.metric("Complexity", "High" if severity >= 70 else "Medium" if severity >= 40 else "Low")
                    with col4:
                        st.metric("Priority", {"critical": "Critical", "high": "High"}.get(level, "Normal"))

                    # "View Code Context" button to toggle visibility
                    if st.button("View Code Context", key=f"view_code_{i}"):
                        # Toggle the state for this specific cycle
                        st.session_state[f"show_code_{i}"] = not st.session_state.get(f"show_code_{i}", False)

                    # Display code context if toggled
                    if st.session_state.get(f"show_code_{i}", False):
                        st.markdown("### 📄 Code Context")
                        
                        project_path = st.session_state.get('project_path')
                        if not project_path:
                            st.error("Project path is not set. Please analyze a project first.")
                        else:
                            project_root = Path(project_path)
                            displayed_files = set()

                            for module_name in cycle['modules']:
                                file_to_read = None
                                
                                # Normalize module name: replace path separators with dots
                                normalized_module_name = module_name.replace('/', '.').replace('\\', '.')
                                if normalized_module_name.endswith('.py'):
                                    normalized_module_name = normalized_module_name[:-3]

                                parts = normalized_module_name.split('.')
                                
                                # Case 1: path/to/module.py
                                potential_path1 = project_root.joinpath(*parts).with_suffix('.py')
                                
                                # Case 2: path/to/package/__init__.py
                                potential_path2 = project_root.joinpath(*parts, '__init__.py')

                                if potential_path1.exists() and potential_path1.is_file():
                                    file_to_read = potential_path1
                                elif potential_path2.exists() and potential_path2.is_file():
                                    file_to_read = potential_path2
                                else:
                                    # Fallback for when module name is already a direct path
                                    direct_path = project_root / module_name
                                    if direct_path.exists() and direct_path.is_file():
                                        file_to_read = direct_path

                                if file_to_read and file_to_read.is_file():
                                    resolved_path_str = str(file_to_read.resolve())
                                    if resolved_path_str in displayed_files:
                                        continue
                                    displayed_files.add(resolved_path_str)

                                    try:
                                        rel_path = file_to_read.relative_to(project_root)
                                        github_file_url = f"{st.session_state.github_url}/blob/main/{rel_path}"
                                        st.markdown(f"**File: [{rel_path}]({github_file_url})** 📎")
                                    except (ValueError, KeyError):
                                        st.markdown(f"**File: `{file_to_read}`** (local)")

                                    try:
                                        with open(file_to_read, 'r', encoding='utf-8') as f:
                                            code_content = f.read()
                                        
                                        lines = code_content.split('\n')
                                        import_section = []
                                        for i, line in enumerate(lines[:30]):
                                            line_num = i + 1
                                            if 'github_url' in st.session_state and st.session_state.github_url:
                                                try:
                                                    rel_path = file_to_read.relative_to(project_root)
                                                    line_url = f"{st.session_state.github_url}/blob/main/{rel_path}#L{line_num}"
                                                    import_section.append(f"[{line_num: >3}]({line_url}) {line}")
                                                except (ValueError, KeyError):
                                                    import_section.append(f"{line_num: >3}  {line}")
                                            else:
                                                import_section.append(f"{line_num: >3}  {line}")
                                        
                                        if len(lines) > 30:
                                            import_section.append("...")

                                        st.code('\n'.join(import_section), language="python")
                                    except Exception as e:
                                        st.error(f"Could not read file `{file_to_read}`: {e}")
                                else:
                                    st.warning(f"File not found for module: `{module_name}`")
                    
                    # LLM Explanation
                    if 'explanation' in cycle and cycle['explanation']:
                        st.markdown("### 🤖 AI Analysis")
                        st.info(cycle['explanation'])
                    
                    # Suggestions
                    if 'suggestions' in cycle and cycle['suggestions']:
                        st.markdown("### 💡 Refactoring Suggestions")
                        
                        # Link to pattern sources
                        patterns_dir = Path(__file__).parent.parent.parent / "knowledge_base" / "patterns"
                        pattern_files = {
                            "extract interface": "extract_interface.yaml",
                            "lazy import": "lazy_import.yaml",
                            "type checking": "type_checking_guard.yaml",
                            "dependency injection": "dependency_injection.yaml"
                        }
                        
                        for j, suggestion in enumerate(cycle['suggestions'], 1):
                            st.markdown(f"{j}. {suggestion}")
                            
                            # Try to link to relevant pattern
                            suggestion_lower = suggestion.lower()
                            for pattern_name, pattern_file in pattern_files.items():
                                if pattern_name in suggestion_lower:
                                    if st.session_state.github_url:
                                        pattern_url = f"{st.session_state.github_url}/blob/main/knowledge_base/patterns/{pattern_file}"
                                        st.markdown(f"   📚 [View {pattern_name.title()} Pattern]({pattern_url})")
                                    else:
                                        st.markdown(f"   📚 Pattern source: `knowledge_base/patterns/{pattern_file}`")
                                    break
                    
                    # Show code context button
                    if st.button(f"View Code Context", key=f"code_{i}"):
                        st.markdown("### 📝 Code Context")
                        
                        # Deduplicate modules and show actual code from the cycle files
                        unique_modules = []
                        seen_paths = set()
                        for module_path in cycle['modules']:
                            # Normalize path for comparison
                            normalized = str(module_path).replace('\\', '/').lower()
                            if normalized not in seen_paths:
                                seen_paths.add(normalized)
                                unique_modules.append(module_path)
                        
                        # Also track displayed files to avoid showing the same file twice
                        displayed_files = set()
                        
                        for module_path in unique_modules[:3]:  # Show first 3 unique files to avoid clutter
                            # Normalize path separators and handle both relative and absolute paths
                            module_path_normalized = str(module_path).replace('\\', '/')
                            
                            if 'project_path' in st.session_state and st.session_state.project_path:
                                # Try joining with project path
                                project_path = Path(st.session_state.project_path)
                                # Handle both relative and absolute module paths
                                if Path(module_path_normalized).is_absolute():
                                    file_path = Path(module_path_normalized)
                                else:
                                    # Try different path combinations
                                    file_path = project_path / module_path_normalized
                                    if not file_path.exists():
                                        # Try with different separators
                                        file_path = project_path / module_path_normalized.replace('/', os.sep)
                            else:
                                file_path = Path(module_path_normalized)
                            
                            # Try to find the file if it doesn't exist at the expected location
                            if not file_path.exists() and 'project_path' in st.session_state and st.session_state.project_path:
                                project_path = Path(st.session_state.project_path)
                                # Search for the file by name in the project
                                filename = Path(module_path_normalized).name
                                for py_file in project_path.rglob(filename):
                                    if py_file.is_file():
                                        file_path = py_file
                                        break
                            
                            # Check if we've already displayed this file (by resolved path)
                            if file_path.exists() and file_path.is_file():
                                file_resolved = str(file_path.resolve())
                                if file_resolved in displayed_files:
                                    continue  # Skip if already displayed
                                displayed_files.add(file_resolved)
                                
                                # Create clickable link if GitHub URL is available
                                if st.session_state.github_url:
                                    # Extract relative path from file_path
                                    try:
                                        if 'project_path' in st.session_state and st.session_state.project_path:
                                            rel_path = file_path.relative_to(st.session_state.project_path)
                                        else:
                                            rel_path = file_path.name
                                        
                                        github_file_url = f"{st.session_state.github_url}/blob/main/{rel_path}"
                                        st.markdown(f"**File: [{module_path}]({github_file_url})** 📎")
                                    except (ValueError, AttributeError):
                                        # ValueError: path not relative to project_path
                                        # AttributeError: file_path or project_path is None
                                        st.markdown(f"**File: `{module_path}`**")
                                else:
                                    st.markdown(f"**File: `{module_path}`** (local)")
                                
                                try:
                                    with open(file_path, 'r', encoding='utf-8') as f:
                                        code_content = f.read()
                                    
                                    # Show just the imports section (first 20 lines or until first class/function)
                                    lines = code_content.split('\n')
                                    import_section = []
                                    line_num = 1
                                    for line in lines[:30]:
                                        # Add clickable line numbers for GitHub
                                        if st.session_state.github_url and 'import' in line:
                                            try:
                                                if 'project_path' in st.session_state and st.session_state.project_path:
                                                    rel_path = file_path.relative_to(st.session_state.project_path)
                                                else:
                                                    rel_path = file_path.name
                                                line_url = f"{st.session_state.github_url}/blob/main/{rel_path}#L{line_num}"
                                                import_section.append(f"# [L{line_num}]({line_url})")
                                            except (ValueError, AttributeError):
                                                # Can't build line URL, skip it
                                                pass
                                        import_section.append(line)
                                        line_num += 1
                                        if line.strip().startswith('class ') or line.strip().startswith('def '):
                                            import_section.append("# ... rest of file ...")
                                            break
                                    
                                    st.code('\n'.join(import_section), language="python")
                                except Exception as e:
                                    st.error(f"Could not read file: {e}")
                            else:
                                st.warning(f"File not found: {module_path} (searched: {file_path})")

# Tab 3: Visualization
with tab3:
    st.header("📊 Dependency Graph Visualization")
    
    if not st.session_state.graph_data:
        st.info("👈 Please analyze a project first")
    else:
        # Visualization options (placed before generation so changes trigger regeneration)
        st.markdown("### Visualization Options")
        col1, col2 = st.columns(2)
        
        with col1:
            show_all_deps = st.checkbox(
                "Show all dependencies", 
                value=st.session_state.get('viz_show_all_deps', True),
                key="viz_show_all_deps",
                help="Show all dependency edges, not just cycle edges"
            )
        
        with col2:
            highlight_cycles_only = st.checkbox(
                "Highlight cycles only", 
                value=st.session_state.get('viz_highlight_cycles_only', False),
                key="viz_highlight_cycles_only",
                help="Show only cycle nodes and their immediate connections"
            )
        
        # Check if we need to regenerate visualization
        # Compare current checkbox values with previously stored values
        prev_show_all_deps = st.session_state.get('viz_show_all_deps_stored', None)
        prev_highlight_cycles_only = st.session_state.get('viz_highlight_cycles_only_stored', None)
        
        graph_changed = (
            st.session_state.get('viz_html') is None or 
            st.session_state.get('viz_graph_hash') != hash(str(st.session_state.graph_data.nodes())) or
            prev_show_all_deps != show_all_deps or
            prev_highlight_cycles_only != highlight_cycles_only
        )
        
        # Auto-generate visualization if not already generated or settings changed
        if graph_changed:
            with st.spinner("🔄 Generating interactive visualization..."):
                try:
                    # Get the graph to visualize
                    G = st.session_state.graph_data
                    
                    # Filter graph if needed
                    if highlight_cycles_only and st.session_state.analysis_results and 'raw_cycles' in st.session_state.analysis_results:
                        # Create subgraph with only cycle nodes and their connections
                        cycle_nodes = set()
                        for cycle in st.session_state.analysis_results['raw_cycles']:
                            cycle_nodes.update(cycle.files)
                        
                        # Include nodes that connect to cycle nodes
                        if show_all_deps:
                            # Include all neighbors of cycle nodes
                            for node in list(cycle_nodes):
                                cycle_nodes.update(G.predecessors(node))
                                cycle_nodes.update(G.successors(node))
                        
                        # Create subgraph
                        G = G.subgraph(cycle_nodes).copy()
                    
                    visualizer = DependencyVisualizer(G)
                    
                    # Set cycles if they exist
                    if st.session_state.analysis_results and 'raw_cycles' in st.session_state.analysis_results:
                        # Filter cycles to only those in the current graph
                        filtered_cycles = []
                        graph_nodes = set(G.nodes())
                        for cycle in st.session_state.analysis_results['raw_cycles']:
                            if any(node in graph_nodes for node in cycle.files):
                                filtered_cycles.append(cycle)
                        visualizer.set_cycles(filtered_cycles)
                    
                    # Generate HTML file in a persistent location
                    viz_dir = Path(tempfile.gettempdir()) / "cdd_viz"
                    viz_dir.mkdir(exist_ok=True)
                    output_path = viz_dir / f"graph_{id(st.session_state.graph_data)}_{show_all_deps}_{highlight_cycles_only}.html"
                    
                    # Generate self-contained HTML with CDN (includes legend and stats)
                    visualizer.generate_html(output_path, height="800px", width="100%")
                    
                    # Read the generated HTML (already self-contained with CDN)
                    with open(output_path, 'r', encoding='utf-8') as f:
                        html_content = f.read()
                    
                    st.session_state.viz_html = html_content
                    st.session_state.viz_graph_hash = hash(str(st.session_state.graph_data.nodes()))
                    st.session_state.viz_path = str(output_path)
                    # Store the values that were used for this generation
                    st.session_state.viz_show_all_deps_stored = show_all_deps
                    st.session_state.viz_highlight_cycles_only_stored = highlight_cycles_only
                    
                    st.success(f"✅ Generated visualization with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
                    
                except Exception as e:
                    st.error(f"Visualization generation error: {str(e)}")
                    st.code(traceback.format_exc())
        
        # Display the visualization
        if st.session_state.get('viz_html'):
            st.markdown("---")
            st.markdown("### 🎨 Interactive Dependency Graph")
            
            # Display mode selector
            col1, col2, col3 = st.columns([2, 2, 1])
            
            with col1:
                display_mode = st.radio(
                    "Display Mode:",
                    ["Embedded (800px)", "Full Screen", "Custom Height"],
                    horizontal=True,
                    key="viz_display_mode"
                )
            
            with col2:
                if display_mode == "Custom Height":
                    custom_height = st.slider("Height (pixels)", 600, 2000, 1200, 50)
                else:
                    custom_height = 800
            
            with col3:
                # Download button
                if st.session_state.get('viz_path'):
                    with open(st.session_state.viz_path, 'rb') as f:
                        st.download_button(
                            label="📥 Download",
                            data=f.read(),
                            file_name="dependency_graph.html",
                            mime="text/html",
                            help="Download as standalone HTML file"
                        )
            
            st.info("💡 **Drag nodes to rearrange** | **Hover for details** | **Zoom with mouse wheel** | **Click and drag to pan** | **Legend in bottom-left corner**")
            
            # Display based on mode
            if display_mode == "Full Screen":
                # Full screen mode - open in new tab
                st.markdown("""
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                            padding: 20px; 
                            border-radius: 10px; 
                            text-align: center;
                            margin: 20px 0;">
                    <h3 style="color: white; margin: 0 0 10px 0;">🚀 Full Screen Visualization</h3>
                    <p style="color: white; margin: 0 0 15px 0;">
                        Click the button below to open the interactive graph in a new browser tab for the best experience!
                    </p>
                """, unsafe_allow_html=True)
                
                # Create a temporary file that can be served
                if st.session_state.get('viz_path'):
                    # Show a button to open in new tab
                    st.markdown(f"""
                    <a href="file://{st.session_state.viz_path}" target="_blank" 
                       style="background-color: white; 
                              color: #667eea; 
                              padding: 12px 24px; 
                              text-decoration: none; 
                              border-radius: 5px; 
                              font-weight: bold;
                              display: inline-block;
                              cursor: pointer;">
                        🌐 Open Full Screen Graph
                    </a>
                    """, unsafe_allow_html=True)
                
                st.markdown("</div>", unsafe_allow_html=True)
                
                # Also show embedded preview
                st.markdown("**Preview (Embedded):**")
                components.html(st.session_state.viz_html, height=600, scrolling=False)
                
            else:
                # Embedded mode with custom or default height
                height_to_use = custom_height if display_mode == "Custom Height" else 800
                
                # Display the HTML visualization with better styling
                components.html(st.session_state.viz_html, height=height_to_use, scrolling=False)
                
                # Add tips below
                st.markdown("""
                <div style="background: #f0f2f6; padding: 15px; border-radius: 8px; margin-top: 10px;">
                    <strong>🎯 Pro Tips:</strong>
                    <ul style="margin: 5px 0; padding-left: 20px;">
                        <li>Use <strong>Full Screen mode</strong> for the best visualization experience</li>
                        <li>Download the HTML file to view offline or share with team</li>
                        <li>Red edges indicate circular dependencies</li>
                        <li>Node size indicates centrality (importance)</li>
                        <li>Color indicates severity: 🟢 Low → 🟡 Medium → 🟠 High → 🔴 Critical</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)

# Tab 4: Fix Suggestions
with tab4:
    st.header("🔧 Automated Fix Suggestions")
    
    if not st.session_state.analysis_results or st.session_state.analysis_results['total_cycles'] == 0:
        st.info("👈 No circular dependencies to fix")
    else:
        st.markdown("""
        This section provides automated refactoring suggestions and code fixes for detected circular dependencies.
        """)
        
        # Select cycle to fix
        cycles = st.session_state.analysis_results['cycles']
        
        cycle_options = [
            f"Cycle {i+1}: {' → '.join(c['modules'][:3])}... (Severity: {c['severity']:.1f}/100)"
            for i, c in enumerate(cycles)
        ]
        
        selected_cycle_idx = st.selectbox(
            "Select a cycle to fix:",
            range(len(cycle_options)),
            format_func=lambda x: cycle_options[x]
        )
        
        selected_cycle = cycles[selected_cycle_idx]
        
        st.markdown("### Selected Cycle Details")
        st.code(" → ".join(selected_cycle['chain']) + " → " + selected_cycle['chain'][0])
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Severity", f"{selected_cycle['severity']:.1f}/100")
            st.metric("Module Count", selected_cycle['size'])
        with col2:
            st.metric("Priority Rank", selected_cycle.get('priority_rank', 'N/A'))
            st.metric("Estimated Effort", selected_cycle.get('estimated_effort', 'N/A'))
        
        # Fix strategies
        st.markdown("### 🛠️ Available Fix Strategies")
        
        fix_strategy = st.selectbox(
            "Choose refactoring strategy:",
            [
                ("Lazy Import", FixStrategy.LAZY_IMPORT),
                ("TYPE_CHECKING Guard", FixStrategy.TYPE_CHECKING),
                ("Extract Interface", FixStrategy.EXTRACT_INTERFACE),
                ("Merge Modules", FixStrategy.MERGE_MODULES)
            ],
            format_func=lambda x: x[0]
        )
        
        strategy_info = {
            FixStrategy.LAZY_IMPORT: """
            **Lazy Import Pattern**
            - Move imports inside functions
            - Defer loading until needed
            - Best for: Optional dependencies
            """,
            FixStrategy.TYPE_CHECKING: """
            **TYPE_CHECKING Guard**
            - Import only for type hints
            - No runtime dependency
            - Best for: Type annotations only
            """,
            FixStrategy.EXTRACT_INTERFACE: """
            **Extract Interface**
            - Create abstract base classes
            - Use dependency injection
            - Best for: Service classes
            """,
            FixStrategy.MERGE_MODULES: """
            **Merge Modules**
            - Combine tightly coupled modules
            - Simplify structure
            - Best for: Small, related modules
            """
        }
        
        st.info(strategy_info[fix_strategy[1]])
        
        # Generated fixes are kept in session state: a Streamlit button is only
        # True on the rerun right after its click, so the "Apply Fix" buttons
        # must be drawn outside the "Generate" button's block to work.
        if st.button("🔧 Generate Automated Fix", type="primary"):
            with st.spinner("Generating fix..."):
                try:
                    # Look up by cycle_id: 'cycles' is sorted by score, while
                    # 'raw_cycles' keeps the analyzer's order.
                    raw_cycle = next(
                        c for c in st.session_state.analysis_results['raw_cycles']
                        if c.cycle_id == selected_cycle['cycle_id']
                    )
                    fixer = AutoFixer(model=st.session_state.get('llm_model'))
                    fixes = fixer.generate_fix_sync(
                        cycle=raw_cycle,
                        project_path=st.session_state.get('project_path', Path('.')),
                        strategy=fix_strategy[1]
                    )
                    st.session_state.generated_fixes = {
                        'cycle_id': selected_cycle['cycle_id'],
                        'fixes': fixes,
                        'diffs': [fixer._generate_diff(f) for f in fixes],
                        'skipped': list(fixer.skipped),
                        'results': {},
                    }
                except Exception as e:
                    st.session_state.generated_fixes = None
                    st.error(f"Error generating fix: {type(e).__name__}: {e}")
                    st.info("Make sure Ollama is running: `ollama serve`")
        
        generated = st.session_state.get('generated_fixes')
        if generated and generated['cycle_id'] == selected_cycle['cycle_id']:
            if generated['fixes']:
                st.success(f"Generated {len(generated['fixes'])} fix(es). Review each diff before applying.")
            else:
                st.warning("No fixes could be generated for this cycle")
            for reason in generated['skipped']:
                st.info(f"Skipped {reason}")
            
            for i, (fix, diff) in enumerate(zip(generated['fixes'], generated['diffs']), 1):
                with st.expander(f"Fix {i}: {fix.description}", expanded=True):
                    st.markdown(f"**File:** `{fix.file_path}`")
                    st.markdown(f"**Strategy:** {fix.strategy.value}")
                    st.markdown("**Diff:**")
                    st.code(diff, language="diff")
                    
                    result = generated['results'].get(i)
                    if result is None:
                        if st.button(f"Apply Fix {i}", key=f"apply_fix_{generated['cycle_id']}_{i}"):
                            outcome = AutoFixer().apply_fixes([fix], dry_run=False)
                            if outcome['applied']:
                                generated['results'][i] = ('success', f"Fix applied to {fix.file_path}")
                            else:
                                error = outcome['errors'][0]['error'] if outcome['errors'] else "unknown error"
                                generated['results'][i] = ('error', f"Fix not applied: {error}")
                            st.rerun()
                    elif result[0] == 'success':
                        st.success(result[1])
                    else:
                        st.error(result[1])

# Tab 5: AI Assistant
with tab5:
    st.header("💬 AI Assistant for Circular Dependencies")
    
    # Initialize chat in session state
    if 'chat_instance' not in st.session_state:
        st.session_state.chat_instance = None
    if 'chat_init_error' not in st.session_state:
        st.session_state.chat_init_error = None
    
    # Show initialization button if not initialized
    if (st.session_state.chat_instance is None and 
        'project_path' in st.session_state and 
        st.session_state.project_path):
        
        # Show any previous error
        if st.session_state.chat_init_error:
            st.error(f"Previous initialization failed: {st.session_state.chat_init_error}")
            st.markdown("""
            **Possible solutions:**
            1. Make sure Ollama is running: `ollama serve`
            2. Try restarting the Streamlit app
            3. Check if you have enough RAM (embedding model needs ~500MB)
            """)
        
        # Manual initialization button
        col1, col2 = st.columns([1, 2])
        with col1:
            use_persistent_db = st.checkbox("Load 42k knowledge base", value=False, 
                help="⚠️ VERY SLOW on GCP (2-5 minutes)! Loads pre-built Django code chunks. Recommended: Keep UNCHECKED for faster initialization.")
            
            if use_persistent_db:
                st.warning("⚠️ Loading 42k knowledge base will take 2-5 minutes on GCP. The app may appear frozen - please wait!")
        with col2:
            if st.button("🚀 Initialize AI Assistant", type="primary"):
                try:
                    # Show progress for initialization
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    def update_progress(step, total, message):
                        progress_bar.progress(step / total)
                        status_text.text(f"Step {step}/{total}: {message}")
                    
                    update_progress(1, 4, "Preparing...")
                    
                    # Get existing analysis results to avoid re-analyzing
                    existing_graph = st.session_state.get('graph_data')
                    existing_cycles = None
                    if st.session_state.analysis_results and 'raw_cycles' in st.session_state.analysis_results:
                        existing_cycles = st.session_state.analysis_results['raw_cycles']
                    
                    update_progress(2, 4, "Initializing RAG system...")
                    
                    # Initialize chat with existing analysis
                    # Use smaller chunk limit for GCP (faster initialization)
                    if use_persistent_db:
                        st.info("⏳ Loading 42k knowledge base - this will take 2-5 minutes on GCP. Please be patient!")
                    
                    update_progress(3, 4, "Loading models and chunks (this may take a while on GCP)...")
                    
                    # Use smaller limits for GCP performance
                    st.session_state.chat_instance = CodebaseChat(
                        st.session_state.project_path,
                        use_persistent_db=use_persistent_db,
                        existing_graph=existing_graph,
                        existing_cycles=existing_cycles,
                        max_files_to_chunk=20,  # Reduced for GCP speed (was 50)
                        model=st.session_state.get('llm_model'),
                    )
                    
                    update_progress(4, 4, "Finalizing...")
                    
                    st.session_state.chat_init_error = None
                    progress_bar.empty()
                    status_text.empty()
                    st.success("✅ AI Assistant ready!")
                    st.rerun()
                except Exception as e:
                    st.session_state.chat_init_error = str(e)
                    st.error(f"Initialization failed: {e}")
                    st.warning("💡 Tip: Try unchecking 'Load 42k knowledge base' for faster initialization on GCP")
                    st.code(traceback.format_exc())
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    def process_chat_message(user_message: str):
        """Helper function to process user input and update chat."""
        # Add user message to history
        st.session_state.chat_history.append({'role': 'user', 'content': user_message})
        
        # Get AI response
        with st.spinner("🧠 AI is thinking..."):
            try:
                response, context = st.session_state.chat_instance.ask_sync(user_message)
                
                # Generate citations from the context
                citations = context.to_streamlit_display(st.session_state.get('github_url'))
                
                # Add AI response to history
                st.session_state.chat_history.append({
                    'role': 'assistant', 
                    'content': response,
                    'citations': citations
                })
            except Exception as e:
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'content': f"Sorry, an error occurred: {type(e).__name__}: {e}"
                })
        
        # Rerun to update the display
        st.rerun()

    # Check if chat is available
    if st.session_state.chat_instance is None:
        st.info("👈 Please analyze a project first to enable the AI Assistant")
        st.markdown("""
        ### To enable the AI Assistant:
        1. Go to the **Input** tab
        2. Analyze a project (Local Directory or GitHub)
        3. Come back here after analysis completes
        4. Make sure Ollama is running (`ollama serve`)
        """)
    else:
        # Two-column layout
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.subheader("Chat with AI about your circular dependencies")
            
            # Quick action buttons based on detected cycles
            if st.session_state.analysis_results and st.session_state.analysis_results['total_cycles'] > 0:
                st.markdown("### 🎯 Quick Questions")
                
                quick_questions = []
                
                if st.session_state.analysis_results['critical_issues'] > 0:
                    quick_questions.append(
                        f"How do I fix the {st.session_state.analysis_results['critical_issues']} critical circular dependencies?"
                    )
                
                if 'cycles' in st.session_state.analysis_results and len(st.session_state.analysis_results['cycles']) > 0:
                    worst_cycle = st.session_state.analysis_results['cycles'][0]
                    cycle_modules = ' → '.join(worst_cycle['chain'][:3]) + "..."
                    quick_questions.extend([
                        f"Explain why the cycle {cycle_modules} is problematic",
                        f"What's the best refactoring pattern for a {worst_cycle['size']}-module cycle?",
                        "Should I use dependency injection or lazy imports here?",
                        "What are the performance impacts of these circular dependencies?"
                    ])
                
                # Display quick question buttons in a grid
                cols = st.columns(2)
                for i, question in enumerate(quick_questions[:4]):
                    with cols[i % 2]:
                        if st.button(question, key=f"quick_{i}", use_container_width=True):
                            process_chat_message(question)
            
            # Chat messages display
            st.markdown("### 💭 Conversation")
            
            # Display chat history
            for message in st.session_state.chat_history:
                with st.chat_message(message['role']):
                    st.write(message['content'])
                    if 'code' in message:
                        st.code(message['code'], language='python')
                    if 'citations' in message:
                        with st.expander("📚 View Sources"):
                            st.markdown(message['citations'], unsafe_allow_html=True)

            # Chat input
            user_input = st.chat_input("Ask about circular dependencies, refactoring patterns, or your specific cycles...")
            
            if user_input:
                process_chat_message(user_input)
        
        with col2:
            st.subheader("📊 Context")
            
            # Show current analysis context
            if st.session_state.analysis_results:
                st.info(f"""
                **Current Analysis:**
                - Total Cycles: {st.session_state.analysis_results['total_cycles']}
                - Critical Issues: {st.session_state.analysis_results['critical_issues']}
                - Files Analyzed: {st.session_state.analysis_results['files_analyzed']}
                - Modules Affected: {st.session_state.analysis_results['modules_affected']}
                """)
                
                # Show top cycles
                if 'cycles' in st.session_state.analysis_results:
                    st.markdown("**Top Cycles:**")
                    for i, cycle in enumerate(st.session_state.analysis_results['cycles'][:3], 1):
                        severity_emoji = "🔴" if cycle['severity'] > 75 else "🟠" if cycle['severity'] > 50 else "🟡"
                        st.text(f"{severity_emoji} Cycle {i}: {cycle['size']} modules")
            
            # Suggested topics
            st.markdown("### 💡 Topics")
            topics = [
                "Dependency injection",
                "Lazy import strategy",
                "Interface extraction",
                "Type checking guards",
                "Breaking service cycles",
                "Model-service separation",
                "Event-driven architecture",
                "Module merging"
            ]
            
            for topic in topics:
                if st.button(f"📖 {topic}", key=f"topic_{topic}", use_container_width=True):
                    process_chat_message(f"Explain {topic} for fixing circular dependencies")
            
            # Clear chat button
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()
            else:
                st.info("👈 Please analyze a project first to enable the AI Assistant")

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; padding: 2rem; color: #666;'>
    <p><strong>Circular Dependency Detective</strong></p>
    <p>Made by Karan, Ritik, Atharva & Akshay</p>
    <p>CS 6120 NLP | Northeastern University</p>
</div>
""", unsafe_allow_html=True)