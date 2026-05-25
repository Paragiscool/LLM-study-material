# 🧠 LLM Study Material

Welcome to the **LLM Study Material** repository! This is a centralized, scalable hub for exploring, learning, and implementing advanced patterns in Large Language Models (LLMs), AI Agents, and related technologies.

## 📁 Repository Structure

To ensure scalability as more tools and concepts are added, this repository is organized into distinct modules:

### 🕸️ LangGraph Course (Current)
Located in the `src/` directory, this module covers the implementation of stateful, multi-actor LLM applications.
- **Chapter 2 & 3:** Core StateGraph, RAG, and Routing.
- **Chapter 4 & 5:** Advanced Evaluation, CRAG (Corrective RAG), and Self-RAG.
- **Chapter 6, 7 & 8:** Adaptive RAG, Agentic Tool Calling, and Multi-Agent Architectures.

### 🔮 Future Modules (Planned)
As the repository scales, the following modules will be added as top-level directories:
- 🏗️ **`/prompt-engineering`**: Advanced prompting techniques (Chain of Thought, Tree of Thoughts, ReAct).
- 🤖 **`/agents`**: Standalone agent architectures and specialized autonomous systems.
- 📚 **`/rag-systems`**: Advanced Retrieval-Augmented Generation using Pinecone, Cohere, etc.
- 🛠️ **`/mcp-tools`**: Model Context Protocol implementations and custom tools.

## 🚀 Getting Started

### Prerequisites
Make sure you have Node.js installed.
```bash
npm install
```

### Environment Variables
Create a `.env` file in the root directory and add your API keys:
```env
CEREBRAS_API_KEY=your_key_here
COHERE_API_KEY=your_key_here
PINECONE_API_KEY=your_key_here
PINECONE_INDEX=your_index_here
```

## 📝 Contribution & Growth
This repository is designed to be a living study guide. Feel free to add new directories for different courses, tutorials, or experimental projects.

---
*Maintained by [Paragiscool](https://github.com/Paragiscool)*
