import os
from dotenv import load_dotenv
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

load_dotenv()

model_name =  "gpt-4o" #"gpt-3.5-turbo-0125"   
# Initialize the LLM
llm = ChatOpenAI(
    model=model_name,
    temperature=0,
    openai_api_key=os.environ.get("OPENAI_API_KEY")
)
# Define the same tools as in the original script
def calculate_tool(expression: str) -> str:
    """Runs a calculation and returns the number - uses Python so be sure to use floating point syntax if necessary"""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error in calculation: {str(e)}"

def course_info_tool(query: str) -> str:
    """Search BT5153 course information for topics like schedule, assignments, grading, contact info, etc."""
    course_data = {
        "schedule": "Classes are on Fridays at COM1-0204. Key dates: Assignment I due 02/13, Assignment II due 02/27, Assignment III due 03/13, Kaggle starts 03/20, Final presentations 05/01",
        "assignments": "Individual Assignments are 50% total: Assignment 1 (10%), Assignment 2 (10%), Assignment 3 (10%), Kaggle Competition (20%)",
        "grading": "Assessment breakdown: Attendance Check (10%), Individual Assignments (50%), Group Project (40%)",
        "contact": "Lecturer: Rui Zhao (diszr@nus.edu.sg), TAs: Dingyu Shi (dingyushi@u.nus.edu), Yang Ding (yding@u.nus.edu)",
        "project": "Group Project (40%): Project proposal (5%), Project presentation (20%), Project final report (15%). Teams of 4-5 members required.",
        "topics": "Course covers advanced ML techniques, NLP, LLMs, transformers, RAG, agent design patterns, model evaluation and deployment",
        "venue": "Class venue is COM1-0204, Fridays",
        "prerequisites": "Basic Python programming knowledge and basic math knowledge required"
    }
    
    query_lower = query.lower()
    
    # Simple keyword matching for demo purposes
    for key, info in course_data.items():
        if key in query_lower or any(word in query_lower for word in key.split()):
            return info
    
    # Default fallback
    return "BT5153 Applied Machine Learning for Business Analytics - NUS MSBA Spring 2026. For specific information, try searching for: schedule, assignments, grading, contact, project, topics, venue, or prerequisites."

# Create LangChain tools
tools = [
    Tool(
        name="calculate",
        func=calculate_tool,
        description="Runs a calculation and returns the number - uses Python so be sure to use floating point syntax if necessary"
    ),
    Tool(
        name="course_info",
        func=course_info_tool,
        description="Search BT5153 course information for topics like schedule, assignments, grading, contact info, etc."
    )
]

# Minimal prompt - just basic instructions without few-shot examples
prompt_template = """You are an assistant that can help with calculations and BT5153 course information.

If a question doesn't require any tools, provide a direct answer.
If you need to use tools, follow the ReAct pattern with Thought, Action, Action Input, Observation.

You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

# Create the prompt
prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["input", "agent_scratchpad"],
    partial_variables={"tools": "\n".join([f"{tool.name}: {tool.description}" for tool in tools]),
                      "tool_names": ", ".join([tool.name for tool in tools])}
)

# Create the ReAct agent
agent = create_react_agent(llm, tools, prompt)

# Create the agent executor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=5,
    handle_parsing_errors=True
)

def query_langchain(question: str):
    """Query the minimal LangChain ReAct agent"""
    try:
        result = agent_executor.invoke({"input": question})
        return result["output"]
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    # Same test queries as the original script
    print('==================Minimal LangChain Test 1====================')
    result1 = query_langchain("How are you")
    print(f"Result: {result1}\n")
    
    print('==================Minimal LangChain Test 2====================')
    result2 = query_langchain("What is 5 + 6, than times by 30")
    print(f"Result: {result2}\n")
    
    print('==================Minimal LangChain Test 3====================')
    result3 = query_langchain("What are the assignment weights in BT5153?")
    print(f"Result: {result3}\n")
    
    print('==================Minimal LangChain Test 4====================')
    result4 = query_langchain("If attendance is worth 10/10 points, what's the minimum I need on individual assignments to pass BT5153 with 50% overall?")
    print(f"Result: {result4}\n")



"""
The [react_langchain_minimal.py](react_langchain_minimal.py) currently uses a basic prompt without examples, which can lead to:
1. Inconsistent tool usage patterns
2. Suboptimal reasoning for domain-specific queries (BT5153 course info)
3. Less predictable multi-turn reasoning behavior
"""

"""
Question: What are the assignment weights in BT5153?
Thought: I need to look up assignment information for the BT5153 course
Action: course_info
Action Input: assignments
Observation: Individual Assignments are 50% total: Assignment 1 (10%), Assignment 2 (10%), Assignment 3 (10%), Kaggle Competition (20%)
Thought: I now know the final answer
Final Answer: The individual assignments in BT5153 are worth 50% total, broken down as: Assignment 1 (10%), Assignment 2 (10%), Assignment 3 (10%), and Kaggle Competition (20%).

Question: If I score 85% on Assignment 1 and 90% on Assignment 2 in BT5153, what would be my total points?
Thought: I need to first find out the weights for these assignments
Action: course_info
Action Input: assignments
Observation: Individual Assignments are 50% total: Assignment 1 (10%), Assignment 2 (10%), Assignment 3 (10%), Kaggle Competition (20%)
Thought: Now I know the weights. I need to calculate: (85 * 0.10) + (90 * 0.10)
Action: calculate
Action Input: (85 * 0.10) + (90 * 0.10)
Observation: 17.5
Thought: I now know the final answer
Final Answer: Based on the BT5153 grading scheme, if you score 85% on Assignment 1 (worth 10%) and 90% on Assignment 2 (worth 10%), you would earn 17.5 points out of the total 50 points available for individual assignments.

Question: How are you?
Thought: This is a simple greeting that doesn't require any tools
Final Answer: Hello! I'm doing well, thank you for asking. I'm here to help you with BT5153 course information and calculations. How can I assist you today?
"""