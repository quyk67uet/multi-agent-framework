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
# 1. CONFIGURATION
# ======================================================
load_dotenv()

# Unified Model Name
MODEL_NAME = "gemini-2.5-flash"

# Define the Shared LLM object for LangChain & CrewAI
gemini_llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    temperature=0.7,
    google_api_key=os.environ["GOOGLE_API_KEY"]
)

# ======================================================
# 2. SHARED STATE
# ======================================================
class UnifiedState(TypedDict):
    user_request: str
    project_plan: str      
    validation_notes: str  
    final_code: str        

# ======================================================
# 3. NODE A: CREWAI (Planning with Gemini)
# ======================================================
def crewai_planner_node(state: UnifiedState):
    print("\n" + "="*60)
    print("[STEP 1/3] CREWAI AGENT - Planning...")
    print("="*60)
    
    try:
        planner = Agent(
            role='Product Manager',
            goal='Create a step-by-step technical plan',
            backstory="You are a veteran PM who breaks down complex tasks.",
            verbose=True,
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
        
        print("\n[OK] CrewAI Planning COMPLETE!")
        print(f"Plan length: {len(str(result))} characters")
        return {"project_plan": str(result)}
    except Exception as e:
        print(f"\n[ERROR] CrewAI Error: {e}")
        return {"project_plan": f"Error in planning: {e}"}

# ======================================================
# 4. NODE B: AGNO (Research with Gemini)
# ======================================================
def agno_research_node(state: UnifiedState):
    print("\n" + "="*60)
    print("[STEP 2/3] AGNO AGENT - Validating...")
    print("="*60)
    
    plan = state['project_plan']
    print(f"Received plan with {len(plan)} characters")
    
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

{plan}

IMPORTANT: You must perform web searches using the DuckDuckGo tool to verify:
1. Each library/API mentioned in the plan - search for their official documentation
2. Confirm the technical approach is valid and current
3. Check if there are any better alternatives or recent updates

After performing searches, provide detailed validation notes including:
- What you searched for
- What you found
- Your validation conclusion"""
        response = validator.run(prompt, debug_mode=False)
        
        print("\n[OK] Agno Validation COMPLETE!")
        print(f"Validation notes length: {len(str(response.content))} characters")
        return {"validation_notes": response.content}
    except Exception as e:
        print(f"\n[ERROR] Agno Error: {e}")
        return {"validation_notes": f"Validation skipped due to error: {e}"}

# ======================================================
# 5. NODE C: CODE GENERATION (Using LangChain + Gemini)
# ======================================================
def code_generation_node(state: UnifiedState):
    print("\n" + "="*60)
    print("[STEP 3/3] LANGCHAIN AGENT - Generating Code...")
    print("="*60)
    
    plan = state['project_plan']
    notes = state['validation_notes']
    
    print(f"Using plan: {len(plan)} chars, notes: {len(str(notes))} chars")
    
    try:
        prompt = f"""
        Based on this plan: {plan}
        
        And these validation notes: {notes}
        
        Write the complete Python code to implement this. 
        Return ONLY the Python code, no explanations.
        """
        
        response = gemini_llm.invoke(prompt)
        
        print("\n[OK] LangChain Code Generation COMPLETE!")
        print(f"Generated code length: {len(response.content)} characters")
        return {"final_code": response.content}
    except Exception as e:
        print(f"\n[ERROR] LangChain Error: {e}")
        return {"final_code": f"Error generating code: {e}"}

# ======================================================
# 6. LANGGRAPH ORCHESTRATOR
# ======================================================
workflow = StateGraph(UnifiedState)

# Add Nodes
workflow.add_node("crewai", crewai_planner_node)
workflow.add_node("agno", agno_research_node)
workflow.add_node("coder", code_generation_node)

# Define Flow
workflow.set_entry_point("crewai")
workflow.add_edge("crewai", "agno")
workflow.add_edge("agno", "coder")
workflow.add_edge("coder", END)

# Compile
app = workflow.compile()

# ======================================================
# 7. MAIN EXECUTION
# ======================================================
if __name__ == "__main__":
    user_request = "Create a Python script to check the weather in London using an API."
    
    print("\n" + "#"*60)
    print(">>> LAUNCHING MULTI-AGENT SYSTEM <<<")
    print(f"Request: {user_request}")
    print("#"*60)
    
    inputs = {"user_request": user_request, "project_plan": "", "validation_notes": "", "final_code": ""}
    
    result = app.invoke(inputs)
    
    print("\n" + "#"*60)
    print(">>> FINAL OUTPUT (All 3 Agents Completed) <<<")
    print("#"*60)
    print(result['final_code'])
    