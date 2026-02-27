import os
from dotenv import load_dotenv
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

load_dotenv()

model_name =  "gpt-4o-2024-08-06" #"gpt-3.5-turbo-0125"   "gpt-4o-2024-08-06"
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
        description="e.g. calculate: 4 * 7 / 3\nRuns a calculation and returns the number - uses Python so be sure to use floating point syntax if necessary"
    ),
    Tool(
        name="course_info",
        func=course_info_tool,
        description="e.g. course_info: assignments\nSearch BT5153 course information for topics like schedule, assignments, grading, contact info, etc."
    )
]

# Create the same prompt as in the original script
prompt_template = """You run in a loop of Thought, Action, Observation.
At the end of the loop you output an Answer
Use Thought to describe your thoughts about the question you have been asked.
Use Action to run one of the actions available to you.
Observation will be the result of running those actions.

Your available actions are:

calculate:
e.g. calculate: 4 * 7 / 3
Runs a calculation and returns the number - uses Python so be sure to use floating point syntax if necessary

course_info:
e.g. course_info: assignments
Search BT5153 course information for topics like schedule, assignments, grading, contact info, etc.

Example session:

Question: What are the assignment weights in BT5153?
Thought: I need to look up assignment information for the BT5153 course
Action: course_info: assignments

You will be called again with this:

Observation: Individual Assignments are 50% total: Assignment 1 (10%), Assignment 2 (10%), Assignment 3 (10%), Kaggle Competition (20%)

You then output:

Answer: The individual assignments in BT5153 are worth 50% total, broken down as: Assignment 1 (10%), Assignment 2 (10%), Assignment 3 (10%), and Kaggle Competition (20%).

Multi-turn example session:

Question: If I score 85% on Assignment 1 and 90% on Assignment 2 in BT5153, what would be my total points from these two assignments?
Thought: I need to first find out the weights for Assignment 1 and Assignment 2 in BT5153
Action: course_info: assignments

You will be called again with this:

Observation: Individual Assignments are 50% total: Assignment 1 (10%), Assignment 2 (10%), Assignment 3 (10%), Kaggle Competition (20%)

Thought: Now I know Assignment 1 is worth 10% and Assignment 2 is worth 10%. I need to calculate the weighted scores: (85% * 10%) + (90% * 10%)
Action: calculate: (85 * 0.10) + (90 * 0.10)

You will be called again with this:

Observation: 17.5

You then output:

Answer: Based on the BT5153 grading scheme, if you score 85% on Assignment 1 (worth 10%) and 90% on Assignment 2 (worth 10%), you would earn 17.5 points out of the total 50 points available for individual assignments.

Note: If a question doesn't require any tools, simply provide a direct answer without using actions.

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
    """Query the LangChain ReAct agent"""
    try:
        result = agent_executor.invoke({"input": question})
        return result["output"]
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    # Same test queries as the original script
    print('==================LangChain Test 1====================')
    result1 = query_langchain("How are you")
    print(f"Result: {result1}\n")
    
    print('==================LangChain Test 2====================')
    result2 = query_langchain("What is 5 + 6, than times by 30")
    print(f"Result: {result2}\n")
    
    print('==================LangChain Test 3====================')
    result3 = query_langchain("What are the assignment weights in BT5153?")
    print(f"Result: {result3}\n")
    
    print('==================LangChain Test 4====================')
    result4 = query_langchain("If attendance is worth 8/10 points, what's the minimum I need on individual assignments to pass BT5153 with 50% overall?")
    print(f"Result: {result4}\n")