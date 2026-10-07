import uuid
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from app.subgraphs.intake import build_intake_graph

graph = build_intake_graph(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": str(uuid.uuid4())}}

result = graph.invoke({"messages": [HumanMessage(input("You: "))], "clarify_rounds": 0}, config)
while "__interrupt__" in result:
    print("Agent:", result["__interrupt__"][0].value["question"])
    result = graph.invoke(Command(resume=input("You: ")), config)

print("\nSpec:", result["spec"].model_dump_json(indent=2) if result["spec"] else None)
print("Last message:", result["messages"][-1].content)