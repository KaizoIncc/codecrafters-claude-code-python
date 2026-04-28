import argparse
import os
import sys
import json
from typing import List, Dict, Any

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

# Tool definitions
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read"
                    }
                },
                "required": ["file_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path of the file to write to"
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file"
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute"
                    }
                }
            }
        }
    }
]


def execute_read(file_path: str) -> str:
    """Execute the Read tool."""
    try:
        with open(file_path, "r") as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {e}"


def execute_write(file_path: str, content: str) -> str:
    """Execute the Write tool."""
    try:
        with open(file_path, "w") as f:
            f.write(content)
        return f"Successfully wrote to {file_path}"
    except Exception as e:
        return f"Error writing to file: {e}"


def execute_bash(command: str) -> str:
    """Execute the Bash tool."""
    try:
        return os.popen(command).read()
    except Exception as e:
        return f"Error executing command: {e}"


def execute_tool(tool_call) -> str:
    """Route tool call to appropriate executor."""
    function_name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)
    
    if function_name == "Read":
        return execute_read(arguments.get("file_path"))
    elif function_name == "Write":
        return execute_write(arguments.get("file_path"), arguments.get("content"))
    elif function_name == "Bash":
        return execute_bash(arguments.get("command"))
    else:
        return f"Unknown tool: {function_name}"


def process_tool_calls(assistant_message, messages: List[Dict[str, Any]]):
    """Process all tool calls from assistant message."""
    for tool_call in assistant_message.tool_calls:
        if tool_call.type == "function":
            result = execute_tool(tool_call)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--prompt", required=True)
    args = parser.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    
    # Initialize conversation history
    messages = [{"role": "user", "content": args.prompt}]
    
    # Agent loop
    while True:
        # Send request to API with current messages
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=TOOLS
        )
        
        # Extract and append assistant message
        assistant_message = chat.choices[0].message
        messages.append({
            "role": "assistant",
            "content": assistant_message.content,
            "tool_calls": assistant_message.tool_calls
        })
        
        # Handle tool calls or finish
        if assistant_message.tool_calls:
            process_tool_calls(assistant_message, messages)
            continue
        else:
            if assistant_message.content:
                print(assistant_message.content)
            break


if __name__ == "__main__":
    main()