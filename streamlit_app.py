import streamlit as st
import os
from typing import TypedDict
from dotenv import load_dotenv

# --- FRAMEWORK IMPORTS ---
from langgraph.graph import StateGraph, END
from crewai import Agent, Task, Crew, Process
from agno.agent import Agent as AgnoAgent
from agno.models.google import Gemini
from agno.tools.duckduckgo import DuckDuckGoTools
from langchain_google_genai import ChatGoogleGenerativeAI

# ======================================================
# CONFIGURATION
# ======================================================
load_dotenv()
MODEL_NAME = "gemini-2.5-flash"

# Initialize LLM
gemini_llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    temperature=0.7,
    google_api_key=os.environ.get("GOOGLE_API_KEY", "")
)

# ======================================================
# SHARED STATE
# ======================================================
class UnifiedState(TypedDict):
    user_request: str
    project_plan: str      
    validation_notes: str  
    final_code: str        

# ======================================================
# AGENT 1: CREWAI (Planning)
# ======================================================
def crewai_planner_node(state: UnifiedState):
    try:
        planner = Agent(
            role='Product Manager',
            goal='Create a step-by-step technical plan',
            backstory="You are a veteran PM who breaks down complex tasks.",
            verbose=False,
            llm="gemini/gemini-2.5-flash",
            allow_delegation=False
        )
        task = Task(
            description=f"Create a step-by-step technical implementation plan for generating Python code to accomplish: {state['user_request']}. Focus on what libraries, APIs, and code structure are needed.",
            expected_output="A detailed technical plan with specific steps for code implementation, including required libraries and APIs.",
            agent=planner
        )
        crew = Crew(agents=[planner], tasks=[task], process=Process.sequential)
        result = crew.kickoff()
        return {"project_plan": str(result)}
    except Exception as e:
        return {"project_plan": f"Error: {e}"}

# ======================================================
# AGENT 2: AGNO (Research)
# ======================================================
def agno_research_node(state: UnifiedState):
    try:
        validator = AgnoAgent(
            name="Tech Validator",
            role="Researcher",
            model=Gemini(id=MODEL_NAME),
            tools=[DuckDuckGoTools()],
            instructions=[
                "You are a technical validator. Use DuckDuckGo search to verify the libraries, APIs, and technical approaches mentioned in the plan.",
                "Search for each library/API mentioned and confirm they exist and are available.",
                "Provide validation notes on whether the plan is technically feasible.",
                "If any library or approach is incorrect, mention it in your validation."
            ],
            markdown=True
        )
        prompt = f"""Review and validate this technical implementation plan. You MUST use DuckDuckGo search to verify any libraries, APIs, or technical approaches mentioned:

{state['project_plan']}

IMPORTANT: You must perform web searches using the DuckDuckGo tool to verify:
1. Each library/API mentioned in the plan - search for their official documentation
2. Confirm the technical approach is valid and current
3. Check if there are any better alternatives or recent updates

After performing searches, provide detailed validation notes including:
- What you searched for
- What you found
- Your validation conclusion"""
        response = validator.run(prompt, debug_mode=False)
        return {"validation_notes": response.content}
    except Exception as e:
        return {"validation_notes": f"Validation skipped: {e}"}

# ======================================================
# AGENT 3: LANGCHAIN (Code Generation)
# ======================================================
def code_generation_node(state: UnifiedState):
    try:
        prompt = f"""
        Based on this plan: {state['project_plan']}
        Validation notes: {state['validation_notes']}
        Write the complete Python code. Return ONLY the code.
        """
        response = gemini_llm.invoke(prompt)
        return {"final_code": response.content}
    except Exception as e:
        return {"final_code": f"Error: {e}"}

# ======================================================
# LANGGRAPH WORKFLOW
# ======================================================
workflow = StateGraph(UnifiedState)
workflow.add_node("crewai", crewai_planner_node)
workflow.add_node("agno", agno_research_node)
workflow.add_node("coder", code_generation_node)
workflow.set_entry_point("crewai")
workflow.add_edge("crewai", "agno")
workflow.add_edge("agno", "coder")
workflow.add_edge("coder", END)
app = workflow.compile()

# ======================================================
# STREAMLIT UI
# ======================================================
st.set_page_config(page_title="Multi-Agent AI", page_icon="🤖", layout="wide")

st.title("🤖 Multi-Agent AI System")
st.markdown("**3 AI Agents working together:** CrewAI (Planning) → Agno (Research) → LangChain (Code)")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("Google API Key", type="password", value=os.environ.get("GOOGLE_API_KEY", ""))
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    st.markdown("---")
    st.markdown("### Frameworks Used")
    st.markdown("- 🟢 **CrewAI** - Planning")
    st.markdown("- 🔵 **Agno** - Research")
    st.markdown("- 🟣 **LangChain** - Code Gen")

# Main input
user_request = st.text_area(
    "📝 Enter your request:",
    placeholder="Example: Create a Python script to check the weather in London using an API.",
    height=100
)

# Process button
if st.button("🚀 Run Multi-Agent Pipeline", type="primary"):
    if not user_request:
        st.error("Please enter a request!")
    elif not os.environ.get("GOOGLE_API_KEY"):
        st.error("Please enter your Google API Key in the sidebar!")
    else:
        # Progress indicators
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info("🟢 **Agent 1:** CrewAI Planning...")
        with col2:
            st.info("🔵 **Agent 2:** Waiting...")
        with col3:
            st.info("🟣 **Agent 3:** Waiting...")
        
        # Run the pipeline
        with st.spinner("Running multi-agent pipeline..."):
            inputs = {
                "user_request": user_request, 
                "project_plan": "", 
                "validation_notes": "", 
                "final_code": ""
            }
            result = app.invoke(inputs)
        
        # Update status
        col1, col2, col3 = st.columns(3)
        with col1:
            st.success("🟢 **Agent 1:** Complete!")
        with col2:
            st.success("🔵 **Agent 2:** Complete!")
        with col3:
            st.success("🟣 **Agent 3:** Complete!")
        
        # Display results
        st.markdown("---")
        
        # Plan
        with st.expander("📋 **Step 1: Technical Plan** (CrewAI)", expanded=False):
            st.markdown(result['project_plan'])
        
        # Validation
        with st.expander("🔍 **Step 2: Validation Notes** (Agno)", expanded=False):
            st.markdown(str(result['validation_notes']))
        
        # Final Code
        st.markdown("### 💻 Final Generated Code (LangChain)")
        st.code(result['final_code'], language="python")
        
        # Download button
        st.download_button(
            label="📥 Download Code",
            data=result['final_code'],
            file_name="generated_code.py",
            mime="text/plain"
        )
