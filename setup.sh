#!/bin/bash
# Setup script for RAG-Anything POC

set -e  # Exit on error

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║                                                              ║"
echo "║         RAG-ANYTHING POC - SETUP SCRIPT                      ║"
echo "║                                                              ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
echo "Checking Python version..."
PYTHON_CMD=""
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
    PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
    PYTHON_VERSION=$(python --version 2>&1 | awk '{print $2}')
else
    echo -e "${RED}❌ Python not found. Please install Python 3.10 or higher.${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Found Python: $PYTHON_VERSION${NC}"

# Check if Python version is >= 3.10
MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)

if [ "$MAJOR" -lt 3 ] || ([ "$MAJOR" -eq 3 ] && [ "$MINOR" -lt 10 ]); then
    echo -e "${RED}❌ Python 3.10 or higher is required. Current version: $PYTHON_VERSION${NC}"
    exit 1
fi

# Check if Ollama is installed
echo ""
echo "Checking Ollama installation..."
if ! command -v ollama &> /dev/null; then
    echo -e "${YELLOW}⚠ Ollama not found.${NC}"
    echo "Please install Ollama from: https://ollama.ai"
    echo "Then run this script again."
    exit 1
fi

echo -e "${GREEN}✓ Ollama is installed${NC}"

# Check if Ollama is running
echo ""
echo "Checking if Ollama is running..."
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo -e "${YELLOW}⚠ Ollama is not running.${NC}"
    echo "Starting Ollama in the background..."
    ollama serve > /dev/null 2>&1 &
    sleep 3

    if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
        echo -e "${RED}❌ Failed to start Ollama. Please start it manually:${NC}"
        echo "  ollama serve"
        exit 1
    fi
fi

echo -e "${GREEN}✓ Ollama is running${NC}"

# Check for required models
echo ""
echo "Checking required Ollama models..."

MODELS_TO_PULL=()

if ! ollama list | grep -q "llama3.2:8b"; then
    echo -e "${YELLOW}⚠ Model 'llama3.2:8b' not found${NC}"
    MODELS_TO_PULL+=("llama3.2:8b")
else
    echo -e "${GREEN}✓ Model 'llama3.2:8b' is available${NC}"
fi

if ! ollama list | grep -q "nomic-embed-text"; then
    echo -e "${YELLOW}⚠ Model 'nomic-embed-text' not found${NC}"
    MODELS_TO_PULL+=("nomic-embed-text")
else
    echo -e "${GREEN}✓ Model 'nomic-embed-text' is available${NC}"
fi

# Pull missing models
if [ ${#MODELS_TO_PULL[@]} -gt 0 ]; then
    echo ""
    echo "Pulling missing models (this may take a few minutes)..."
    for model in "${MODELS_TO_PULL[@]}"; do
        echo "  Pulling $model..."
        ollama pull "$model"
    done
    echo -e "${GREEN}✓ All models downloaded${NC}"
fi

# Create virtual environment
echo ""
echo "Setting up Python virtual environment..."

if [ -d "venv" ]; then
    echo -e "${YELLOW}⚠ Virtual environment already exists${NC}"
    read -p "Do you want to recreate it? (y/N): " RECREATE
    if [[ $RECREATE =~ ^[Yy]$ ]]; then
        echo "Removing old virtual environment..."
        rm -rf venv
        $PYTHON_CMD -m venv venv
        echo -e "${GREEN}✓ Virtual environment recreated${NC}"
    else
        echo "Using existing virtual environment"
    fi
else
    $PYTHON_CMD -m venv venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip > /dev/null 2>&1
echo -e "${GREEN}✓ pip upgraded${NC}"

# Install dependencies
echo ""
echo "Installing Python dependencies..."
echo "  (This may take a few minutes...)"
pip install -r requirements.txt > /dev/null 2>&1

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Dependencies installed successfully${NC}"
else
    echo -e "${RED}❌ Failed to install dependencies${NC}"
    echo "Try running manually: pip install -r requirements.txt"
    exit 1
fi

# Create .env file if it doesn't exist
echo ""
echo "Setting up environment configuration..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo -e "${GREEN}✓ Created .env file${NC}"
else
    echo -e "${YELLOW}⚠ .env file already exists (not overwriting)${NC}"
fi

# Verify installation
echo ""
echo "Verifying installation..."

# Test custom parser
if $PYTHON_CMD -c "from parsers.custom_parser import CustomPDFParser" 2>/dev/null; then
    echo -e "${GREEN}✓ Custom parser OK${NC}"
else
    echo -e "${RED}❌ Custom parser failed to import${NC}"
fi

# Test Ollama integration
if $PYTHON_CMD -c "from ollama_models import get_ollama_client; get_ollama_client()" 2>/dev/null; then
    echo -e "${GREEN}✓ Ollama integration OK${NC}"
else
    echo -e "${RED}❌ Ollama integration failed${NC}"
fi

# Summary
echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║                                                              ║"
echo "║                    SETUP COMPLETE! ✓                         ║"
echo "║                                                              ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
echo "Next steps:"
echo ""
echo "1. Activate the virtual environment:"
echo "   ${GREEN}source venv/bin/activate${NC}"
echo ""
echo "2. Add PDF files to the data directory:"
echo "   ${GREEN}cp /path/to/your/files.pdf data/${NC}"
echo ""
echo "3. Ingest the PDFs:"
echo "   ${GREEN}python main.py ingest${NC}"
echo ""
echo "4. Start querying:"
echo "   ${GREEN}python main.py query \"What are the main topics?\"${NC}"
echo ""
echo "   Or use interactive mode:"
echo "   ${GREEN}python main.py interactive${NC}"
echo ""
echo "For more information, see README.md or QUICKSTART.md"
echo ""
