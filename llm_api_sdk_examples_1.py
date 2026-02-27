"""
LLM API & SDK Hands-On Examples
================================
This file demonstrates the different layers of LLM developer tools:
1. Raw API calls (HTTP requests)
2. Client SDKs (OpenAI, Anthropic)
3. Cross-provider compatibility (LiteLLM, OpenRouter)
4. Tool/Function calling
5. LangChain (chains, prompts, model abstraction)
6. LangGraph (stateful agents with cycles)

Requirements:
    pip install openai anthropic litellm httpx langchain langchain-openai langchain-anthropic langgraph

Set environment variables:
    export OPENAI_API_KEY="sk-..."
    export ANTHROPIC_API_KEY="sk-ant-..."
"""

import os
import json
import httpx

# =============================================================================
# PART 1: RAW API CALLS (No SDK)
# =============================================================================
# This is the lowest level - direct HTTP requests to the API endpoints.
# You handle everything: headers, JSON serialization, error handling.

def example_1a_raw_api_openai():
    """
    Raw HTTP call to OpenAI API - no SDK at all.
    This is what the SDK does under the hood.
    """
    print("\n" + "="*60)
    print("EXAMPLE 1A: Raw API Call to OpenAI")
    print("="*60)
    
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "user", "content": "Say 'Hello from raw API!' in exactly 5 words."}
        ],
        "max_tokens": 50
    }
    
    # Make the HTTP request manually
    with httpx.Client() as client:
        response = client.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
    
    print(f"Response: {data['choices'][0]['message']['content']}")
    print(f"Tokens used: {data['usage']['total_tokens']}")
    return data


def example_1b_raw_api_anthropic():
    """
    Raw HTTP call to Anthropic API - no SDK at all.
    Note the different endpoint structure and headers.
    """
    print("\n" + "="*60)
    print("EXAMPLE 1B: Raw API Call to Anthropic")
    print("="*60)
    
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": os.environ.get('ANTHROPIC_API_KEY'),
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01"  # Required version header
    }
    payload = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 50,
        "messages": [
            {"role": "user", "content": "Say 'Hello from raw API!' in exactly 5 words."}
        ]
    }
    
    with httpx.Client() as client:
        response = client.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
    
    print(f"Response: {data['content'][0]['text']}")
    print(f"Tokens: input={data['usage']['input_tokens']}, output={data['usage']['output_tokens']}")
    return data


# =============================================================================
# PART 2: CLIENT SDKs (OpenAI & Anthropic)
# =============================================================================
# SDKs wrap the API calls with convenient methods, type hints, and error handling.

def example_2a_openai_sdk():
    """
    OpenAI Python SDK - the standard way to call OpenAI.
    Much cleaner than raw HTTP calls.
    """
    print("\n" + "="*60)
    print("EXAMPLE 2A: OpenAI SDK")
    print("="*60)
    
    from openai import OpenAI
    
    client = OpenAI()  # Automatically uses OPENAI_API_KEY env var
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say 'Hello from OpenAI SDK!' in exactly 5 words."}
        ],
        max_tokens=50
    )
    
    print(f"Response: {response.choices[0].message.content}")
    print(f"Model: {response.model}")
    print(f"Tokens: {response.usage.total_tokens}")
    return response


def example_2b_anthropic_sdk():
    """
    Anthropic Python SDK - the standard way to call Claude.
    Note the slightly different API structure (messages vs chat.completions).
    """
    print("\n" + "="*60)
    print("EXAMPLE 2B: Anthropic SDK")
    print("="*60)
    
    from anthropic import Anthropic
    
    client = Anthropic()  # Automatically uses ANTHROPIC_API_KEY env var
    
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=50,
        system="You are a helpful assistant.",  # System is a top-level param in Anthropic
        messages=[
            {"role": "user", "content": "Say 'Hello from Anthropic SDK!' in exactly 5 words."}
        ]
    )
    
    print(f"Response: {response.content[0].text}")
    print(f"Model: {response.model}")
    print(f"Tokens: input={response.usage.input_tokens}, output={response.usage.output_tokens}")
    return response


def example_2c_sdk_with_streaming():
    """
    Streaming responses - both SDKs support this.
    Useful for real-time output in chat applications.
    """
    print("\n" + "="*60)
    print("EXAMPLE 2C: Streaming with SDKs")
    print("="*60)
    
    from openai import OpenAI
    from anthropic import Anthropic
    
    # OpenAI streaming
    print("\n--- OpenAI Streaming ---")
    openai_client = OpenAI()
    stream = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Count from 1 to 5 slowly."}],
        max_tokens=50,
        stream=True
    )
    print("Output: ", end="")
    for chunk in stream:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()
    
    # Anthropic streaming
    print("\n--- Anthropic Streaming ---")
    anthropic_client = Anthropic()
    print("Output: ", end="")
    with anthropic_client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=50,
        messages=[{"role": "user", "content": "Count from 1 to 5 slowly."}]
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
    print()


# =============================================================================
# PART 3: CROSS-PROVIDER COMPATIBILITY
# =============================================================================
# Use one interface to call multiple providers.

def example_3a_openai_sdk_with_anthropic():
    """
    Using OpenAI SDK to call Claude by changing base_url.
    Works for basic calls but may miss provider-specific features.
    """
    print("\n" + "="*60)
    print("EXAMPLE 3A: OpenAI SDK → Claude (base_url swap)")
    print("="*60)
    
    from openai import OpenAI
    
    # Point OpenAI SDK to Anthropic's API
    client = OpenAI(
        api_key=os.environ.get('ANTHROPIC_API_KEY'),
        base_url="https://api.anthropic.com/v1/"
    )
    
    try:
        response = client.chat.completions.create(
            model="claude-sonnet-4-20250514",
            messages=[
                {"role": "user", "content": "Say 'Hello from OpenAI SDK to Claude!' in 6 words."}
            ],
            max_tokens=50
        )
        print(f"Response: {response.choices[0].message.content}")
    except Exception as e:
        print(f"Note: Direct base_url swap may have limitations: {e}")
        print("Consider using LiteLLM or OpenRouter for better compatibility.")


def example_3b_litellm_unified():
    """
    LiteLLM - One interface for 100+ providers.
    Handles all the API differences transparently.
    """
    print("\n" + "="*60)
    print("EXAMPLE 3B: LiteLLM Unified Interface")
    print("="*60)
    
    from litellm import completion
    
    prompt = "What company created you? Reply in exactly 5 words."
    
    # Call Claude
    print("\n--- Calling Claude via LiteLLM ---")
    claude_response = completion(
        model="claude-sonnet-4-20250514",  # LiteLLM recognizes this as Anthropic
        messages=[{"role": "user", "content": prompt}],
        max_tokens=50
    )
    print(f"Claude: {claude_response.choices[0].message.content}")
    
    # Call GPT-4 (same interface!)
    print("\n--- Calling GPT-4 via LiteLLM ---")
    gpt_response = completion(
        model="gpt-4o-mini",  # LiteLLM recognizes this as OpenAI
        messages=[{"role": "user", "content": prompt}],
        max_tokens=50
    )
    print(f"GPT-4: {gpt_response.choices[0].message.content}")
    
    # The response format is identical - easy to swap models!
    print("\n--- Same response structure for both ---")
    print(f"Both use: response.choices[0].message.content")


def example_3c_openrouter():
    """
    OpenRouter - One API key for all models.
    Uses OpenAI SDK format but routes to any provider.
    """
    print("\n" + "="*60)
    print("EXAMPLE 3C: OpenRouter (One Key, All Models)")
    print("="*60)
    
    from openai import OpenAI
    
    # You need an OpenRouter API key for this
    openrouter_key = os.environ.get('OPENROUTER_API_KEY')
    if not openrouter_key:
        print("Skipping: Set OPENROUTER_API_KEY to run this example")
        return
    
    client = OpenAI(
        api_key=openrouter_key,
        base_url="https://openrouter.ai/api/v1"
    )
    
    # Call Claude through OpenRouter
    response = client.chat.completions.create(
        model="anthropic/claude-sonnet-4-20250514",  # Provider/model format
        messages=[{"role": "user", "content": "Say hello in 3 words."}],
        max_tokens=50
    )
    print(f"Claude via OpenRouter: {response.choices[0].message.content}")
    
    # Call GPT-4 through OpenRouter (same client!)
    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "Say hello in 3 words."}],
        max_tokens=50
    )
    print(f"GPT-4 via OpenRouter: {response.choices[0].message.content}")


# =============================================================================
# PART 4: TOOL/FUNCTION CALLING
# =============================================================================
# Both providers support tools, but with slightly different formats.

def example_4a_openai_tools():
    """
    OpenAI function/tool calling.
    The model decides when to call tools and with what arguments.
    """
    print("\n" + "="*60)
    print("EXAMPLE 4A: OpenAI Tool Calling")
    print("="*60)
    
    from openai import OpenAI
    
    client = OpenAI()
    
    # Define a tool
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather in a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                }
            }
        }
    ]
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "What's the weather in Tokyo?"}],
        tools=tools,
        tool_choice="auto"
    )
    
    message = response.choices[0].message
    if message.tool_calls:
        tool_call = message.tool_calls[0]
        print(f"Model wants to call: {tool_call.function.name}")
        print(f"With arguments: {tool_call.function.arguments}")
        
        # In a real app, you'd execute the tool and send results back
        # This is the "loop" that Agent SDKs automate
    else:
        print(f"Response: {message.content}")


def example_4b_anthropic_tools():
    """
    Anthropic tool calling.
    Similar concept, slightly different format.
    """
    print("\n" + "="*60)
    print("EXAMPLE 4B: Anthropic Tool Calling")
    print("="*60)
    
    from anthropic import Anthropic
    
    client = Anthropic()
    
    # Define a tool (Anthropic format)
    tools = [
        {
            "name": "get_weather",
            "description": "Get the current weather in a city",
            "input_schema": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                },
                "required": ["city"]
            }
        }
    ]
    
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=200,
        messages=[{"role": "user", "content": "What's the weather in Tokyo?"}],
        tools=tools
    )
    
    # Check if Claude wants to use a tool
    for block in response.content:
        if block.type == "tool_use":
            print(f"Model wants to call: {block.name}")
            print(f"With arguments: {block.input}")
        elif block.type == "text":
            print(f"Text response: {block.text}")


def example_4c_manual_tool_loop():
    """
    Manual tool execution loop with OpenAI - what you'd write without an Agent SDK.
    Then the same behavior using the OpenAI Assistants API (agent SDK).
    """
    print("\n" + "="*60)
    print("EXAMPLE 4C: Manual Tool Loop (OpenAI) vs Agent SDK (Assistants API)")
    print("="*60)

    # -------------------------------------------------------------------------
    # PART 1: Manual tool loop with OpenAI Chat Completions
    # -------------------------------------------------------------------------
    from openai import OpenAI

    client = OpenAI()

    def get_weather(city: str, unit: str = "celsius") -> str:
        return f"The weather in {city} is 22°{'C' if unit == 'celsius' else 'F'} and sunny."

    def get_time(city: str) -> str:
        return f"The current time in {city} is 3:30 PM."

    tool_functions = {"get_weather": get_weather, "get_time": get_time}

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather in a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Get current time in a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
    ]

    messages = [{"role": "user", "content": "What's the weather AND time in Tokyo?"}]

    print("\n--- Part 1: Manual tool loop (OpenAI Chat Completions) ---")
    print(f"User: {messages[0]['content']}\n")

    max_iterations = 5
    for i in range(max_iterations):
        print(f"--- Iteration {i+1} ---")

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=500,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        message = response.choices[0].message

        # Done when no tool calls
        if not message.tool_calls:
            if message.content:
                print(f"Final answer: {message.content}")
            break

        # Build assistant message and tool results (OpenAI format)
        assistant_message = {
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in message.tool_calls
            ],
        }
        messages.append(assistant_message)

        # OpenAI expects one message per tool result with role "tool" (not "user")
        for tc in message.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            print(f"  Tool call: {name}({args})")
            result = tool_functions[name](**args)
            print(f"  Tool result: {result}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    print("\n^ That loop is exactly what the Agent SDK (Assistants API) automates below.\n")

    # -------------------------------------------------------------------------
    # PART 2: Same behavior using OpenAI Assistants API (Agent SDK)
    # -------------------------------------------------------------------------
    print("--- Part 2: Agent SDK (OpenAI Assistants API) ---")
    print("Same question; the API runs the tool loop for you.\n")

    # Create assistant with tools
    assistant = client.beta.assistants.create(
        name="Weather & Time Helper",
        instructions="You help with weather and time. Use the tools when needed.",
        model="gpt-4o-mini",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather in a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_time",
                    "description": "Get current time in a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            },
        ],
    )

    thread = client.beta.threads.create(
        messages=[{"role": "user", "content": "What's the weather AND time in Tokyo?"}]
    )

    run = client.beta.threads.runs.create(thread_id=thread.id, assistant_id=assistant.id)

    # Agent SDK loop: poll and submit tool outputs until completed
    while run.status in ("queued", "in_progress"):
        run = client.beta.threads.runs.retrieve(thread_id=thread.id, run_id=run.id)

    while run.status == "requires_action":
        tool_calls = run.required_action.submit_tool_outputs.tool_calls
        outputs = []
        for tc in tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            print(f"  [Assistants API] Tool: {name}({args})")
            result = tool_functions[name](**args)
            outputs.append({"tool_call_id": tc.id, "output": result})
        run = client.beta.threads.runs.submit_tool_outputs(
            thread_id=thread.id, run_id=run.id, tool_outputs=outputs
        )
        while run.status in ("queued", "in_progress"):
            run = client.beta.threads.runs.retrieve(thread_id=thread.id, run_id=run.id)

    if run.status == "completed":
        msgs = client.beta.threads.messages.list(thread_id=thread.id, order="desc", limit=1)
        if msgs.data:
            content = msgs.data[0].content[0]
            if hasattr(content, "text"):
                print(f"Final answer: {content.text.value}")

    print("\n^ Same outcome; Part 2 used the Assistants API (agent SDK) instead of a manual loop.")


# =============================================================================
# PART 5: LANGCHAIN - Chains, Prompts, and Model Abstraction
# =============================================================================
# LangChain provides a unified interface plus powerful abstractions like
# prompt templates, output parsers, and chains.

def example_5a_langchain_basics():
    """
    LangChain basics - Model abstraction and prompt templates.
    Same code works with any supported model.
    """
    print("\n" + "="*60)
    print("EXAMPLE 5A: LangChain Basics")
    print("="*60)
    
    from langchain_openai import ChatOpenAI
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import HumanMessage, SystemMessage
    
    # Initialize models - same interface for both!
    gpt = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    claude = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0)
    
    messages = [
        SystemMessage(content="You are a helpful assistant. Be concise."),
        HumanMessage(content="What's 2+2? Reply with just the number.")
    ]
    
    # Same .invoke() method for any model
    print("\n--- Same interface, different models ---")
    print(f"GPT-4: {gpt.invoke(messages).content}")
    print(f"Claude: {claude.invoke(messages).content}")


def example_5b_langchain_prompt_templates():
    """
    Prompt templates - Reusable, parameterized prompts.
    Great for production applications.
    """
    print("\n" + "="*60)
    print("EXAMPLE 5B: LangChain Prompt Templates")
    print("="*60)
    
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    
    # Define a reusable template
    template = ChatPromptTemplate.from_messages([
        ("system", "You are an expert in {domain}. Be concise."),
        ("human", "Explain {concept} in one sentence.")
    ])
    
    llm = ChatOpenAI(model="gpt-4o-mini")
    
    # Create a chain: template -> model
    chain = template | llm
    
    # Reuse with different parameters
    print("\n--- Same template, different inputs ---")
    
    response1 = chain.invoke({"domain": "physics", "concept": "gravity"})
    print(f"Physics/Gravity: {response1.content}")
    
    response2 = chain.invoke({"domain": "cooking", "concept": "caramelization"})
    print(f"Cooking/Caramelization: {response2.content}")


def example_5c_langchain_output_parsers():
    """
    Output parsers - Get structured data from LLM responses.
    """
    print("\n" + "="*60)
    print("EXAMPLE 5C: LangChain Output Parsers")
    print("="*60)
    
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import JsonOutputParser
    from pydantic import BaseModel, Field
    
    # Define expected output structure
    class MovieReview(BaseModel):
        title: str = Field(description="Movie title")
        rating: int = Field(description="Rating from 1-10")
        summary: str = Field(description="One sentence summary")
    
    parser = JsonOutputParser(pydantic_object=MovieReview)
    
    template = ChatPromptTemplate.from_messages([
        ("system", "You are a movie critic. {format_instructions}"),
        ("human", "Review the movie: {movie}")
    ])
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # Chain with parser
    chain = template | llm | parser
    
    result = chain.invoke({
        "movie": "The Matrix",
        "format_instructions": parser.get_format_instructions()
    })
    
    print(f"\nStructured output:")
    print(f"  Title: {result['title']}")
    print(f"  Rating: {result['rating']}/10")
    print(f"  Summary: {result['summary']}")


def example_5d_langchain_tools():
    """
    LangChain tool calling - Cleaner than raw SDK tool calls.
    """
    print("\n" + "="*60)
    print("EXAMPLE 5D: LangChain Tools")
    print("="*60)
    
    from langchain_openai import ChatOpenAI
    from langchain_core.tools import tool
    
    # Define tools with decorators - much cleaner!
    @tool
    def get_weather(city: str) -> str:
        """Get the current weather in a city."""
        return f"Weather in {city}: 22°C, sunny"
    
    @tool
    def get_population(city: str) -> str:
        """Get the population of a city."""
        populations = {"tokyo": "14 million", "london": "9 million", "paris": "2 million"}
        return f"Population of {city}: {populations.get(city.lower(), 'unknown')}"
    
    # Bind tools to model
    llm = ChatOpenAI(model="gpt-4o-mini")
    llm_with_tools = llm.bind_tools([get_weather, get_population])
    
    # Model decides which tool to use
    response = llm_with_tools.invoke("What's the weather in Tokyo?")
    
    print(f"\nModel response with tool calls:")
    if response.tool_calls:
        for tc in response.tool_calls:
            print(f"  Tool: {tc['name']}")
            print(f"  Args: {tc['args']}")
    else:
        print(f"  {response.content}")


def example_5e_langchain_simple_chain():
    """
    LangChain Expression Language (LCEL) - Composable chains.
    The | operator pipes data through components.
    """
    print("\n" + "="*60)
    print("EXAMPLE 5E: LangChain Expression Language (LCEL)")
    print("="*60)
    
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    
    # Build a chain with | operator
    prompt = ChatPromptTemplate.from_template(
        "Translate '{text}' to {language}. Only output the translation."
    )
    llm = ChatOpenAI(model="gpt-4o-mini")
    parser = StrOutputParser()
    
    # Chain: prompt -> llm -> parser
    translation_chain = prompt | llm | parser
    
    print("\n--- Translation chain ---")
    result = translation_chain.invoke({"text": "Hello, world!", "language": "Japanese"})
    print(f"English -> Japanese: {result}")
    
    result = translation_chain.invoke({"text": "Hello, world!", "language": "French"})
    print(f"English -> French: {result}")
    
    # Chains can be composed further
    prompt2 = ChatPromptTemplate.from_template(
        "Make this more formal: {text}"
    )
    formal_chain = prompt2 | llm | parser
    
    # Chain of chains!
    full_chain = translation_chain | (lambda x: {"text": x}) | formal_chain
    
    print("\n--- Chained chains (translate -> formalize) ---")
    result = full_chain.invoke({"text": "Hey, what's up?", "language": "Spanish"})
    print(f"Result: {result}")


# =============================================================================
# PART 6: LANGGRAPH - Stateful Agents with Cycles
# =============================================================================
# LangGraph extends LangChain for complex, stateful, multi-step workflows.
# Key difference: LangGraph supports CYCLES (loops), LangChain chains are linear.

def example_6a_langgraph_basics():
    """
    LangGraph basics - State, nodes, and edges.
    Think of it as a state machine for LLM applications.
    """
    print("\n" + "="*60)
    print("EXAMPLE 6A: LangGraph Basics - Simple Graph")
    print("="*60)
    
    from typing import TypedDict
    from langgraph.graph import StateGraph, START, END
    
    # Define state schema
    class State(TypedDict):
        message: str
        step_count: int
    
    # Define node functions
    def step_one(state: State) -> State:
        print(f"  Step 1: Received '{state['message']}'")
        return {"message": state["message"] + " -> processed", "step_count": 1}
    
    def step_two(state: State) -> State:
        print(f"  Step 2: Received '{state['message']}'")
        return {"message": state["message"] + " -> finished", "step_count": 2}
    
    # Build the graph
    graph = StateGraph(State)
    graph.add_node("step_one", step_one)
    graph.add_node("step_two", step_two)
    
    # Define edges (flow)
    graph.add_edge(START, "step_one")
    graph.add_edge("step_one", "step_two")
    graph.add_edge("step_two", END)
    
    # Compile and run
    app = graph.compile()
    
    print("\nRunning simple graph:")
    result = app.invoke({"message": "Hello", "step_count": 0})
    print(f"\nFinal state: {result}")


def example_6b_langgraph_conditional():
    """
    LangGraph conditional edges - Branching based on state.
    This is where LangGraph shines over simple chains.
    """
    print("\n" + "="*60)
    print("EXAMPLE 6B: LangGraph Conditional Routing")
    print("="*60)
    
    from typing import TypedDict, Literal
    from langgraph.graph import StateGraph, START, END
    
    class State(TypedDict):
        query: str
        category: str
        response: str
    
    def classify(state: State) -> State:
        """Classify the query type."""
        query = state["query"].lower()
        if "weather" in query:
            category = "weather"
        elif "math" in query or "calculate" in query:
            category = "math"
        else:
            category = "general"
        print(f"  Classifier: '{state['query']}' -> {category}")
        return {"category": category}
    
    def handle_weather(state: State) -> State:
        print(f"  Weather handler activated")
        return {"response": "🌤️ Weather queries go to weather API"}
    
    def handle_math(state: State) -> State:
        print(f"  Math handler activated")
        return {"response": "🔢 Math queries go to calculator"}
    
    def handle_general(state: State) -> State:
        print(f"  General handler activated")
        return {"response": "💬 General queries go to LLM"}
    
    def route_query(state: State) -> Literal["weather", "math", "general"]:
        """Router function - returns next node name."""
        return state["category"]
    
    # Build graph with conditional routing
    graph = StateGraph(State)
    
    graph.add_node("classify", classify)
    graph.add_node("weather", handle_weather)
    graph.add_node("math", handle_math)
    graph.add_node("general", handle_general)
    
    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        route_query,
        {"weather": "weather", "math": "math", "general": "general"}
    )
    graph.add_edge("weather", END)
    graph.add_edge("math", END)
    graph.add_edge("general", END)
    
    app = graph.compile()
    
    print("\nTesting different queries:")
    for query in ["What's the weather?", "Calculate 5+3", "Tell me a joke"]:
        print(f"\nQuery: '{query}'")
        result = app.invoke({"query": query, "category": "", "response": ""})
        print(f"Response: {result['response']}")


def example_6c_langgraph_agent_loop():
    """
    LangGraph ReAct Agent - The killer feature: CYCLES!
    This is the same tool loop from Part 4, but declarative.
    """
    print("\n" + "="*60)
    print("EXAMPLE 6C: LangGraph Agent with Tool Loop")
    print("="*60)
    
    from typing import TypedDict, Annotated, Literal
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.message import add_messages
    from langchain_openai import ChatOpenAI
    from langchain_core.tools import tool
    from langchain_core.messages import HumanMessage, ToolMessage
    
    # Define tools
    @tool
    def get_weather(city: str) -> str:
        """Get current weather in a city."""
        return f"Weather in {city}: 22°C and sunny"
    
    @tool
    def get_time(city: str) -> str:
        """Get current time in a city."""
        return f"Current time in {city}: 3:30 PM"
    
    tools = [get_weather, get_time]
    tool_map = {t.name: t for t in tools}
    
    # State with message history
    class AgentState(TypedDict):
        messages: Annotated[list, add_messages]
    
    # Initialize model with tools
    llm = ChatOpenAI(model="gpt-4o-mini").bind_tools(tools)
    
    def agent(state: AgentState) -> AgentState:
        """Call the LLM."""
        print(f"  Agent: Thinking...")
        response = llm.invoke(state["messages"])
        return {"messages": [response]}
    
    def tool_executor(state: AgentState) -> AgentState:
        """Execute tool calls."""
        last_message = state["messages"][-1]
        results = []
        
        for tool_call in last_message.tool_calls:
            print(f"  Tool: Executing {tool_call['name']}({tool_call['args']})")
            tool_fn = tool_map[tool_call["name"]]
            result = tool_fn.invoke(tool_call["args"])
            results.append(
                ToolMessage(content=result, tool_call_id=tool_call["id"])
            )
        
        return {"messages": results}
    
    def should_continue(state: AgentState) -> Literal["tools", "end"]:
        """Check if we need to run tools or finish."""
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return "end"
    
    # Build the graph with a CYCLE
    graph = StateGraph(AgentState)
    
    graph.add_node("agent", agent)
    graph.add_node("tools", tool_executor)
    
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")  # <- THE CYCLE! Tools go back to agent
    
    app = graph.compile()
    
    print("\nRunning agent with tool loop:")
    print("Query: 'What is the weather AND time in Tokyo?'\n")
    
    result = app.invoke({
        "messages": [HumanMessage(content="What's the weather AND time in Tokyo?")]
    })
    
    print(f"\nFinal response: {result['messages'][-1].content}")
    print("\n^ Compare this to Example 4C - same result, but declarative!")


def example_6d_langgraph_vs_langchain():
    """
    Side-by-side comparison: When to use LangChain vs LangGraph.
    """
    print("\n" + "="*60)
    print("EXAMPLE 6D: LangChain vs LangGraph - When to Use Which")
    print("="*60)
    
    comparison = """
    ┌─────────────────────────────────────────────────────────────────┐
    │                    LANGCHAIN vs LANGGRAPH                       │
    ├─────────────────────────────────────────────────────────────────┤
    │ LANGCHAIN (Chains)                                              │
    │ ─────────────────                                               │
    │ • Linear pipelines: A → B → C → D                               │
    │ • Great for: prompt templates, output parsing, simple RAG       │
    │ • No cycles - once you pass a step, you can't go back           │
    │                                                                 │
    │ Example use cases:                                              │
    │   - Translate text → Summarize → Format                         │
    │   - Query → Retrieve docs → Generate answer                     │
    │   - Input → Validate → Process → Output                         │
    ├─────────────────────────────────────────────────────────────────┤
    │ LANGGRAPH (Graphs)                                              │
    │ ──────────────────                                              │
    │ • Stateful graphs with CYCLES: A → B → C → B → C → D            │
    │ • Great for: agents, multi-turn tools, human-in-the-loop       │
    │ • Supports persistence, streaming, time-travel debugging        │
    │                                                                 │
    │ Example use cases:                                              │
    │   - ReAct agent: Think → Act → Observe → Think (loop)           │
    │   - Multi-agent: Agent A ↔ Agent B (back-and-forth)             │
    │   - Human approval: Generate → Review → (Approve/Reject) → ...  │
    ├─────────────────────────────────────────────────────────────────┤
    │ DECISION GUIDE                                                  │
    │ ──────────────                                                  │
    │ "Do I need loops or conditional branching?"                     │
    │    NO  → Use LangChain (LCEL chains)                            │
    │    YES → Use LangGraph                                          │
    │                                                                 │
    │ "Is my workflow a straight pipeline?"                           │
    │    YES → LangChain                                              │
    │    NO  → LangGraph                                              │
    │                                                                 │
    │ "Do I need to persist state between runs?"                      │
    │    YES → LangGraph (has built-in checkpointing)                 │
    │    NO  → Either works                                           │
    └─────────────────────────────────────────────────────────────────┘
    """
    print(comparison)


# =============================================================================
# PART 7: COMPARISON SUMMARY
# =============================================================================

def print_comparison_summary():
    """Print a summary of when to use each approach."""
    print("\n" + "="*60)
    print("SUMMARY: The Complete LLM Developer Stack")
    print("="*60)
    
    summary = """
    ┌─────────────────────────────────────────────────────────────────┐
    │                    THE LLM DEVELOPER STACK                      │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                 │
    │   YOUR APPLICATION                                              │
    │         │                                                       │
    │         ▼                                                       │
    │   ┌─────────────────────────────────────────────────────────┐   │
    │   │ LANGGRAPH          │ Stateful agents, cycles, workflows │   │
    │   │ (or OpenAI Agents) │ Multi-step tool use, persistence   │   │
    │   └─────────────────────────────────────────────────────────┘   │
    │         │ uses                                                  │
    │         ▼                                                       │
    │   ┌─────────────────────────────────────────────────────────┐   │
    │   │ LANGCHAIN          │ Chains, prompts, output parsers    │   │
    │   │                    │ Model abstraction, RAG pipelines   │   │
    │   └─────────────────────────────────────────────────────────┘   │
    │         │ uses                                                  │
    │         ▼                                                       │
    │   ┌─────────────────────────────────────────────────────────┐   │
    │   │ CLIENT SDKs        │ openai, anthropic, langchain-*     │   │
    │   │ (or LiteLLM)       │ Type-safe API calls, streaming     │   │
    │   └─────────────────────────────────────────────────────────┘   │
    │         │ calls                                                 │
    │         ▼                                                       │
    │   ┌─────────────────────────────────────────────────────────┐   │
    │   │ REST APIs          │ api.openai.com, api.anthropic.com  │   │
    │   │                    │ HTTP endpoints, raw access         │   │
    │   └─────────────────────────────────────────────────────────┘   │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────┐
    │ LAYER              │ USE WHEN                                   │
    ├─────────────────────────────────────────────────────────────────┤
    │ Raw API            │ Learning, debugging, max control           │
    │ (httpx/requests)   │                                            │
    ├─────────────────────────────────────────────────────────────────┤
    │ Native SDK         │ Production with one provider               │
    │ (openai/anthropic) │ Need provider-specific features            │
    ├─────────────────────────────────────────────────────────────────┤
    │ LiteLLM            │ Multi-provider, A/B testing                │
    │                    │ Unified interface locally                  │
    ├─────────────────────────────────────────────────────────────────┤
    │ OpenRouter         │ One API key for all models                 │
    │                    │ Quick prototyping                          │
    ├─────────────────────────────────────────────────────────────────┤
    │ LangChain          │ Prompt templates, output parsing           │
    │                    │ Simple RAG, linear pipelines               │
    │                    │ Model-agnostic code                        │
    ├─────────────────────────────────────────────────────────────────┤
    │ LangGraph          │ Agents with tool loops (CYCLES!)           │
    │                    │ Multi-agent systems                        │
    │                    │ Human-in-the-loop workflows                │
    │                    │ State persistence between runs             │
    └─────────────────────────────────────────────────────────────────┘
    
    RECOMMENDED LEARNING PATH:
    ──────────────────────────
    1. Start with Native SDKs (openai, anthropic) - understand the basics
    2. Try LiteLLM when you need to compare models
    3. Add LangChain for prompt templates and simple chains
    4. Graduate to LangGraph when you need agents with loops
    
    KEY INSIGHT:
    ────────────
    The main difference between LangChain and LangGraph is CYCLES:
    • LangChain: A → B → C (linear, no going back)
    • LangGraph: A → B → C → B → C → D (can loop until done)
    
    If your LLM needs to "try again" or "keep going until done", use LangGraph.
    """
    print(summary)


# =============================================================================
# MAIN - Run all examples
# =============================================================================

if __name__ == "__main__":
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║           LLM API & SDK Hands-On Examples                     ║
    ║                                                               ║
    ║  This script demonstrates the different layers of LLM tools:  ║
    ║  Raw API → SDK → LiteLLM → LangChain → LangGraph              ║
    ║                                                               ║
    ║  Make sure you have API keys set as environment variables.    ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)
    
    # Check for API keys
    has_openai = bool(os.environ.get('OPENAI_API_KEY'))
    has_anthropic = bool(os.environ.get('ANTHROPIC_API_KEY'))
    
    print(f"API Keys detected:")
    print(f"  - OpenAI: {'✓' if has_openai else '✗ (set OPENAI_API_KEY)'}")
    print(f"  - Anthropic: {'✓' if has_anthropic else '✗ (set ANTHROPIC_API_KEY)'}")
    
    if not (has_openai or has_anthropic):
        print("\nPlease set at least one API key to run examples.")
        exit(1)
    
    # Check for optional dependencies
    has_langchain = False
    has_langgraph = False
    try:
        import langchain
        has_langchain = True
    except ImportError:
        pass
    try:
        import langgraph
        has_langgraph = True
    except ImportError:
        pass
    
    print(f"\nOptional dependencies:")
    print(f"  - LangChain: {'✓' if has_langchain else '✗ (pip install langchain langchain-openai langchain-anthropic)'}")
    print(f"  - LangGraph: {'✓' if has_langgraph else '✗ (pip install langgraph)'}")
    
    # Run examples based on available keys
    try:
        # Part 1: Raw API
        print("\n" + "▓"*60)
        print("▓ PART 1: RAW API CALLS")
        print("▓"*60)
        if has_openai:
            example_1a_raw_api_openai()
        if has_anthropic:
            example_1b_raw_api_anthropic()
        
        # Part 2: Client SDKs
        print("\n" + "▓"*60)
        print("▓ PART 2: CLIENT SDKs (OpenAI & Anthropic)")
        print("▓"*60)
        if has_openai:
            example_2a_openai_sdk()
        if has_anthropic:
            example_2b_anthropic_sdk()
        
        # Part 2c: Streaming (needs both for full demo)
        if has_openai and has_anthropic:
            example_2c_sdk_with_streaming()
        
        # Part 3: Cross-provider
        print("\n" + "▓"*60)
        print("▓ PART 3: CROSS-PROVIDER COMPATIBILITY")
        print("▓"*60)
        if has_anthropic:
            example_3a_openai_sdk_with_anthropic()
        if has_openai and has_anthropic:
            example_3b_litellm_unified()
        example_3c_openrouter()  # Will skip if no key
        
        # Part 4: Tool calling
        print("\n" + "▓"*60)
        print("▓ PART 4: TOOL/FUNCTION CALLING")
        print("▓"*60)
        if has_openai:
            example_4a_openai_tools()
        if has_anthropic:
            example_4b_anthropic_tools()
            example_4c_manual_tool_loop()
        
        # Part 5: LangChain
        if has_langchain and has_openai:
            print("\n" + "▓"*60)
            print("▓ PART 5: LANGCHAIN")
            print("▓"*60)
            example_5a_langchain_basics()
            example_5b_langchain_prompt_templates()
            example_5c_langchain_output_parsers()
            example_5d_langchain_tools()
            example_5e_langchain_simple_chain()
        elif not has_langchain:
            print("\n" + "▓"*60)
            print("▓ PART 5: LANGCHAIN (SKIPPED - install langchain)")
            print("▓"*60)
        
        # Part 6: LangGraph
        if has_langgraph and has_openai:
            print("\n" + "▓"*60)
            print("▓ PART 6: LANGGRAPH")
            print("▓"*60)
            example_6a_langgraph_basics()
            example_6b_langgraph_conditional()
            example_6c_langgraph_agent_loop()
            example_6d_langgraph_vs_langchain()
        elif not has_langgraph:
            print("\n" + "▓"*60)
            print("▓ PART 6: LANGGRAPH (SKIPPED - install langgraph)")
            print("▓"*60)
        
        # Summary
        print("\n" + "▓"*60)
        print("▓ PART 7: SUMMARY")
        print("▓"*60)
        print_comparison_summary()
        
    except ImportError as e:
        print(f"\nMissing dependency: {e}")
        print("Install with: pip install openai anthropic litellm httpx langchain langchain-openai langchain-anthropic langgraph")
    except Exception as e:
        print(f"\nError: {e}")
        raise
