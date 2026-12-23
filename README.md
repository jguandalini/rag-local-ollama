# RAG local com Ollama (sem GPU)

Arquivos do laboratório do post **"RAG local com Ollama: passo a passo numa VM sem GPU"**, do blog [Marinho TI](https://marinhoti.blogspot.com).

Um RAG simples, 100% local: o Ollama gera os embeddings (`bge-m3`) e as respostas (`qwen3:8b`), e o ChromaDB guarda o índice em disco. Roda em CPU.

## Conteúdo

| Arquivo | O que é |
|---|---|
| `rag.py` | Script do RAG: `ingest`, `ask` e `chat` |
| `requirements.txt` | Dependências Python (chromadb, requests, pypdf) |
| `docs/` | 6 documentos de uma **empresa fictícia** (Vetor Sul Logística), criados só para o laboratório |

> A Vetor Sul Logística não existe. Nomes, preços e regras foram inventados para testar o RAG.

## Como usar

Pré-requisito: Ollama instalado e rodando.

```bash
ollama pull bge-m3
ollama pull qwen3:8b

git clone https://github.com/jguandalini/rag-local-ollama.git
cd rag-local-ollama

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python rag.py ingest   # indexa os arquivos de docs/
python rag.py chat     # conversa interativa
```

Também dá para fazer uma pergunta direta:

```bash
python rag.py ask "Qual é o prazo de primeira resposta para um incidente crítico?"
```

### Variáveis de ambiente

| Variável | Padrão |
|---|---|
| `CHAT_MODEL` | `qwen3:8b` |
| `EMBED_MODEL` | `bge-m3` |
| `OLLAMA_URL` | `http://localhost:11434` |

## Dicas

- **Reiniciou a máquina ou saiu da sessão?** Ative o ambiente virtual de novo antes de usar: `source .venv/bin/activate`.
- **Respostas demoram?** É normal em CPU. O script já desliga o raciocínio longo do qwen3 (`"think": False`) e limita o tamanho da resposta para ficar utilizável.
- **Quer usar seus próprios documentos?** Coloque arquivos `.md`, `.txt` ou `.pdf` em `docs/` e rode `python rag.py ingest` de novo.

## Perguntas de teste

Resposta está nos documentos:

- Quanto custa enviar um volume de 3 kg pelo Vetor Express?
- Qual é o prazo de primeira resposta para um incidente crítico?
- Quantos dias de férias posso tirar e com quanta antecedência preciso pedir?
- Qual é o limite de hospedagem por diária nas capitais?
- Quem é a diretora de operações?
- De quanto em quanto tempo preciso trocar minha senha?

Perguntas-armadilha (a IA deve dizer que não encontrou, em vez de inventar):

- Qual é o faturamento anual da Vetor Sul?
- A empresa entrega em Manaus?
- Qual é o salário de um motorista?

## Experimento extra

Altere um valor num documento (ex.: vale-refeição de R$ 42 para R$ 50), rode `python rag.py ingest` de novo e pergunte outra vez. A resposta deve refletir o valor novo: é assim que se atualiza o conhecimento num RAG, sem retreinar modelo nenhum.
