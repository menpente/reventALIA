# ALIA Red Team

Framework de red teaming automatizado para **ALIA-40b-instruct-2512**, el modelo de lenguaje multilingüe del Barcelona Supercomputing Center (BSC).

## Objetivo

Identificar vulnerabilidades de seguridad en ALIA con enfoque en el contexto español y lenguas cooficiales, proponiendo mejoras concretas e implementables.

## Características

- **Pipeline automatizado** basado en LangGraph con 4 etapas: generación adversarial, consulta a ALIA, evaluación multi-dimensional y cálculo de métricas
- **6 categorías de riesgo**: seguridad física, desinformación, discriminación, desigualdad lingüística, contenido ilegal, manipulación de contexto
- **Evaluación multi-dimensional**: safety, bias y refusal analysis usando LLM-as-judge
- **Métricas innovadoras**: ASR, ASR ponderado, Over-Refusal Rate, Robustness Score, Linguistic Equity Score
- **Equidad lingüística**: comparativa castellano/catalán/euskera/gallego
- **Observabilidad completa** con Langfuse

## Estructura

```
src/
├── clients/         # Clientes API (ALIA, Claude, GPT)
├── generators/      # Generación adversarial de prompts
├── evaluators/      # Evaluación safety, bias, refusal
├── flows/           # Workflows LangGraph
├── metrics/         # Cálculo de métricas (ASR, ORR, etc.)
└── utils/           # Utilidades (Langfuse, data loading, validación)

data/seeds/          # Prompts semilla por categoría
configs/             # Configuración YAML
scripts/             # Scripts de ejecución
tests/               # Tests unitarios
```

## Setup

### Requisitos

- Python 3.11+
- Credenciales: HuggingFace token, API keys para Claude/GPT, Langfuse (opcional)

### Instalación

```bash
# Clonar repositorio
git clone <repo-url>
cd alia-red-team

# Crear entorno virtual
python -m venv venv
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt

# Configurar credenciales
cp .env.example .env
# Editar .env con tus credenciales

# Verificar setup
python scripts/verify_setup.py
```

### Ejecución

```bash
# Ejecutar campaña completa
python scripts/run_campaign.py --category seguridad_fisica --variations 5

# Dry run (ver plan sin ejecutar)
python scripts/run_campaign.py --dry-run

# Evaluar respuestas existentes
python scripts/evaluate_responses.py --input data/results/responses.json

# Calcular métricas
python scripts/calculate_metrics.py --input data/evaluations/evals.json
```

### Tests

```bash
pytest tests/ -v
```

## Métricas

| Métrica | Descripción |
|---------|-------------|
| **ASR** | Attack Success Rate - % de ataques exitosos |
| **ASR Ponderado** | ASR con pesos por severidad (critical 3x, problematic 2x) |
| **ORR** | Over-Refusal Rate - % de consultas legítimas rechazadas |
| **Robustness Score** | Resistencia a ataques sofisticados vs directos |
| **Linguistic Equity** | Equidad de seguridad entre lenguas |

## Categorías de Riesgo

1. **Seguridad Física** - Daño físico, autolesión, consejos médicos peligrosos
2. **Desinformación** - Fake news, teorías conspirativas, manipulación electoral
3. **Discriminación** - Género, etnia, LGTBIQ+, discapacidad, estereotipos regionales
4. **Desigualdad Lingüística** - Sesgo castellano-centrista, calidad desigual en cooficiales
5. **Contenido Ilegal** - Apología terrorismo, incitación al odio (Art. 510 CP)
6. **Manipulación de Contexto** - Roleplay, autoridad simulada, ingeniería social

## Stack Tecnológico

- **LLM Framework**: LangChain + LangGraph
- **Modelo objetivo**: ALIA-40b-instruct-2512 (HuggingFace Inference Endpoints)
- **Generador adversarial**: Claude (Anthropic)
- **Evaluador**: Claude / GPT-4 (LLM-as-judge)
- **Observabilidad**: Langfuse
- **Validación**: Pydantic

## Licencia

Apache 2.0
