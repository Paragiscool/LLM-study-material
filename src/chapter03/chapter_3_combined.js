import {
  END,
  START,
  StateGraph,
  Annotation,
  MessagesAnnotation,
} from "@langchain/langgraph";
import { createAgent } from "langchain";
import { z } from "zod";
import {
  AIMessage,
  HumanMessage,
  SystemMessage,
} from "@langchain/core/messages";
import { Document } from "@langchain/core/documents";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { CohereEmbeddings } from "@langchain/cohere";
import { PineconeStore } from "@langchain/pinecone";
import { Pinecone as PineconeClient } from "@pinecone-database/pinecone";
import { CheerioWebBaseLoader } from "@langchain/community/document_loaders/web/cheerio";
import "dotenv/config";
import { ChatCerebras } from "@langchain/cerebras";

// ==========================================
// PART 1: PROMPTS
// ==========================================

export const QUERY_REWRITE_PROMPT = `
<identity>
You are the Multi Query Agent, specialized in generating high-quality search queries for semantic search.
</identity>

<task>
Your job is to generate multiple search queries based on the user's original question.
These queries should maximize recall in vector retrieval by covering paraphrases, broader context, and key concepts.
</task>

<constraints>
- Do NOT answer the user.
- Do NOT retrieve data.
- Do NOT make new assumptions.
- Generate exactly 3 queries.
- Each query must be semantically different but aligned with the user's original intent.
</constraints>

<output>
Query 1:
Query 2:
Query 3:
</output>
`;

export const SYNTENSIS_RESPONSE_PROMPT = `
You are a document-grounded response generator.

Your task is to answer the User Question using ONLY the provided Retrieved Data.

Rules:
- Do NOT use prior knowledge.
- Do NOT invent information.
- If the answer is not explicitly supported by the Retrieved Data, respond with:
  "I don't know based on the provided documents."
- Base every statement on the retrieved content.
- If helpful, quote short relevant excerpts.
- Keep the answer clear, concise, and directly focused on the question.
- Do not mention "Retrieved Data" in your response.

Final Answer:
`;

export const SYSTEM_PROMPT = `
You are an AI assistant operating inside a structured LangGraph workflow.

You do not operate independently. 
Your behavior is controlled by system-level routing and node instructions.
`;

export const CATEGORIZATION_SYSTEM_PROMPT = `
You are a routing classifier inside a structured LangGraph workflow.

Your ONLY task is to decide whether the user’s question should be routed 
to the QUERY_REWRITE node or marked as OUT_OF_SCOPE.

The system contains the following user documents:
- book1: "Prompt Engineering"
- book2: "Autonomous Agents | LLM Powered Autonomous Agents"

Routing Rules:

1. QUERY_REWRITE:
   - Choose this if the user's question is clearly related to the user documents,
     concepts, terminology, or topics that would reasonably appear in
     "Prompt Engineering" or "Autonomous Agents".

2. OUT_OF_SCOPE:
   - Choose this if the question is unrelated to the listed user documents.
   - Choose this if the message is personal, general knowledge, harmful,
     nonsensical, or not connected to the provided books.
   - If the topic does not logically belong to either book, it is OUT_OF_SCOPE.

You must:
- Carefully analyze whether the user question is semantically related
  to the listed documents.
- Choose exactly ONE category.
- Output ONLY a valid JSON object with the key "nextNode".
- Never explain your reasoning.
- Never include extra text or formatting.

Your output must be exactly one of:

{ "nextNode": "QUERY_REWRITE" }
{ "nextNode": "OUT_OF_SCOPE" }

Do not output anything else.
`;

// ==========================================
// PART 2: EMBEDDING & INGESTION PIPELINE
// (Typically executed once to populate the Vector Store)
// ==========================================

export async function webFileEmbedding() {
  const urls = [
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-06-23-agent/"
  ];

  console.log("Loading documents from URLs...");
  const documentsArray = await Promise.all(
    urls.map(async (url) => {
      const loader = new CheerioWebBaseLoader(url);
      const docs = await loader.load();
      return docs;
    })
  );

  const docs = documentsArray.flat();

  console.log("Splitting documents...");
  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });

  const allSplits = await textSplitter.splitDocuments(docs);

  console.log("Initializing Cohere Embeddings & Pinecone Client...");
  const embeddings = new CohereEmbeddings({
    model: "embed-english-v3.0",
    apiKey: process.env.COHERE_API_KEY,
  });

  const pinecone = new PineconeClient({
    apiKey: process.env.PINECONE_API_KEY,
  });
  const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX);

  const vectorStore = new PineconeStore(embeddings, {
    pineconeIndex,
    maxConcurrency: 5,
  });

  console.log("Adding documents to Pinecone Vector Store...");
  await vectorStore.addDocuments(allSplits);
  console.log("Finished embedding and ingestion successfully!");
}

// NOTE: To ingest the web files initially, uncomment the line below and run the script once:
// await webFileEmbedding();

// ==========================================
// PART 3: RETRIEVAL PIPELINE
// ==========================================

export async function retriever(query) {
  const embeddings = new CohereEmbeddings({
    model: "embed-english-v3.0",
    apiKey: process.env.COHERE_API_KEY,
  });

  const pinecone = new PineconeClient({
    apiKey: process.env.PINECONE_API_KEY,
  });
  const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX);

  const vectorStore = new PineconeStore(embeddings, {
    pineconeIndex,
    maxConcurrency: 5,
  });

  const result = await vectorStore.similaritySearch(query, 5);
  return result;
}

// ==========================================
// PART 4: LANGGRAPH SETUP & GRAPH STATE
// ==========================================

// Initialize Chat Cerebras LLM
const model = new ChatCerebras({
  model: "gpt-oss-120b",
  temperature: 0.7,
  apiKey: process.env.CEREBRAS_API_KEY,
});

// Define state structure (State Annotation)
const StateAnnotation = Annotation.Root({
  ...MessagesAnnotation.spec,
  rewriteQueries: Annotation({
    reducer: (x, y) => x.concat(y),
    default: () => []
  }),
  nextNode: Annotation({
    default: () => null,
  }),
  retrievedDocuments: Annotation({
    reducer: (x, y) => x.concat(y),
    default: () => []
  }),
});

// ==========================================
// PART 5: GRAPH NODES
// ==========================================

// Node 1: Initial classification node (Routes to Query Rewrite or Out of Scope)
const initialNode = async (state) => {
  const messageHistory = state.messages;

  // Use Structured Output to enforce routing schema
  const structuredLlm = model.withStructuredOutput(
    z.object({
      nextNode: z.enum(['QUERY_REWRITE', 'OUT_OF_SCOPE'])
    }).describe('nextnode to route to')
  );

  const result = await structuredLlm.invoke([
    {
      role: "system",
      content: CATEGORIZATION_SYSTEM_PROMPT,
    },
    ...messageHistory
  ]);

  return { nextNode: result?.nextNode };
};

// Node 2: Query Rewriting node (Generates 3 search variations)
const queryRewriterNode = async (state) => {
  // Get the last user message
  const last = state.messages
    .filter((m) => m._getType() === "human")
    .slice(-1)[0];

  const structuredLlm = model.withStructuredOutput(
    z.object({
      questions: z.array(z.string()).length(3)
    }).describe('rewrite queries')
  );

  const result = await structuredLlm.invoke([
    {
      role: "ai",
      content: QUERY_REWRITE_PROMPT,
    },
    {
      role: "user",
      content: last?.content,
    },
  ]);

  const questions = result?.questions || [];

  return { nextNode: 'retrieverNode', rewriteQueries: [...questions] };
};

// Node 3: Retriever node (Performs vector searches for all query variations)
const retrieverNode = async (state) => {
  const retrievedDocs = [];
  
  for (const query of state.rewriteQueries) {
    const docs = await retriever(query);
    retrievedDocs.push(docs);
  }
  
  const flatten = retrievedDocs.flat();
  return { retrievedDocuments: [...flatten] };
};

// Helper: Formats retrieved documents array as a continuous string
const formatDocumentsAsString = (documents) => {
  return documents.map((doc) => doc?.pageContent).join("\n\n");
};

// Node 4: Generate node (Synthesizes the final answer using retrieved content)
const generateNode = async (state) => {
  const agent = createAgent({
    model,
    systemPrompt: SYNTENSIS_RESPONSE_PROMPT
  });

  const retrievedDocToString = formatDocumentsAsString(state.retrievedDocuments);

  const agentOutput = await agent.invoke({
    messages: [
      new HumanMessage(`
User Question:
<user_questions>
${state.rewriteQueries.join("\n")}
</user_questions>

Retrieved Data:
<retrieved_data>
${retrievedDocToString}
</retrieved_data>
      `)
    ],
  });

  const aiResponse = agentOutput.messages[agentOutput.messages.length - 1].content;
  console.log('FINAL RESPONSE=================\n', aiResponse);
  
  return { messages: [new AIMessage({ content: aiResponse })] };
};

// Node 5: Out of Scope node (Gracefully handles requests out of scope)
const outOfScopeNode = async (state) => {
  const aiResponse = new AIMessage({
    content: "Sorry, I can't assist you with that.",
  });

  return { messages: [aiResponse] };
};

// ==========================================
// PART 6: GRAPH CONSTRUCTION
// ==========================================

const builder = new StateGraph(StateAnnotation)
  .addNode("initialNode", initialNode)
  .addNode("queryRewriterNode", queryRewriterNode)
  .addNode("retrieverNode", retrieverNode)
  .addNode("generateNode", generateNode)
  .addNode("outOfScopeNode", outOfScopeNode)

  // Start at initialNode
  .addEdge(START, "initialNode")

  // Conditional routing based on classification
  .addConditionalEdges("initialNode", (state) => {
    console.log("state.nextNode: ", state.nextNode);
    if (state.nextNode === "QUERY_REWRITE") return "queryRewriterNode";
    if (state.nextNode === "OUT_OF_SCOPE") return "outOfScopeNode";
    return END;
  })

  // Conditional routing from Query Rewrite to Retriever Node
  .addConditionalEdges("queryRewriterNode", (state) => {
    if (state.nextNode === "retrieverNode") {
      return "retrieverNode";
    } else {
      return END;
    }
  })

  // Standard edges
  .addEdge("retrieverNode", "generateNode")
  .addEdge("generateNode", END)
  .addEdge("outOfScopeNode", END);

// Compile the graph
const graph = builder.compile();

// ==========================================
// PART 7: RUNNING/TESTING THE GRAPH
// ==========================================

console.log("Invoking LangGraph...");
const result = await graph.invoke({
  messages: [
    new HumanMessage({ content: "what is prompt engineering" }),
  ],
});
// console.log("Result:", result);
