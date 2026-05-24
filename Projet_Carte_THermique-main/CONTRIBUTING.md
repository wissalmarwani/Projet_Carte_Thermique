# CONTRIBUTING TO HETMAPS CV CORE

Thank you for your interest in contributing to Hetmaps CV Core! We welcome bug reports, feature requests, documentation improvements, and code contributions.

## 📋 Development Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Visshopai/Projet_Carte_THermique.git
cd Projet_Carte_THermique
```

### 2. Create Virtual Environment
```bash
# Using Python's venv
python3.13 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using Poetry
poetry install
poetry shell
```

### 3. Install Development Dependencies
```bash
pip install -e ".[dev]"
# or
poetry install --with dev
```

## 🐛 Reporting Issues

Before reporting an issue, please:
1. **Search existing issues** - Check if someone has already reported the problem
2. **Include reproduction steps** - Provide minimal code to reproduce the issue
3. **Add system info** - OS, Python version, relevant package versions
4. **Attach logs** - Include error messages and stack traces

### Issue Template
```markdown
**Description**: Brief description of the bug/feature

**Environment**:
- OS: [e.g., Ubuntu 22.04, macOS 13, Windows 11]
- Python version: [e.g., 3.13]
- GPU: [if applicable, e.g., NVIDIA RTX 3080]

**Steps to Reproduce**:
1. [First step]
2. [Second step]
3. ...

**Expected Behavior**: What should happen

**Actual Behavior**: What actually happens

**Logs/Screenshots**: Include relevant output
```

## 🎯 Feature Requests

We love new ideas! To suggest a feature:
1. **Check existing issues** - Someone may have suggested it already
2. **Describe the use case** - Why is this feature useful?
3. **Provide examples** - How would users interact with this feature?

## 💻 Code Contributions

### 1. Fork and Create a Branch
```bash
git checkout -b feature/amazing-feature
# or
git checkout -b fix/bug-description
```

### 2. Make Your Changes
- Follow PEP 8 style guide
- Add type hints where possible
- Write docstrings for new functions/classes
- Add comments for complex logic

### 3. Add Tests
```bash
pytest tests/
pytest tests/ --cov=hetmaps_cv  # With coverage
```

### 4. Format and Lint
```bash
# Format code with Black
black src/

# Check code style
flake8 src/

# Type checking
mypy src/
```

### 5. Update Documentation
- Add docstrings to your code
- Update README if adding features
- Add examples if creating new functionality
- Update CHANGELOG

### 6. Commit and Push
```bash
git add .
git commit -m "feat: add amazing feature"
git push origin feature/amazing-feature
```

### 7. Create Pull Request
- Reference related issues: `Fixes #123`
- Describe your changes clearly
- Include screenshots/GIFs for UI changes
- Highlight any breaking changes

## 📝 Code Style Guide

### Python Style
```python
# Type hints
from typing import List, Dict, Optional

def process_video(
    video_path: str,
    output_dir: str,
    save_annotated: bool = False,
) -> Dict[str, Any]:
    """
    Process a video file.
    
    Args:
        video_path: Path to input video
        output_dir: Output directory
        save_annotated: Whether to save annotated video
        
    Returns:
        Dictionary with processing results
        
    Raises:
        FileNotFoundError: If video file not found
        ValueError: If video format not supported
    """
    pass

# Docstring format (Google style)
class VideoProcessor:
    """Processes retail video for analytics.
    
    Attributes:
        model_path: Path to YOLO model
        confidence_threshold: Detection confidence threshold
    """
    pass
```

### Naming Conventions
- **Classes**: `PascalCase` (e.g., `VideoProcessor`)
- **Functions**: `snake_case` (e.g., `process_video`)
- **Constants**: `UPPER_SNAKE_CASE` (e.g., `DEFAULT_FPS`)
- **Private**: Prefix with `_` (e.g., `_internal_method`)

## 🧪 Testing

### Write Tests
```python
# tests/test_video_processor.py
import pytest
from hetmaps_cv import VideoStopEventProcessor

class TestVideoProcessor:
    @pytest.fixture
    def processor(self):
        return VideoStopEventProcessor(pose_model_path="models/yolov8n-pose.pt")
    
    def test_initialization(self, processor):
        assert processor is not None
        assert processor.person_confidence_threshold == 0.5
    
    def test_invalid_model(self):
        with pytest.raises(FileNotFoundError):
            VideoStopEventProcessor(pose_model_path="nonexistent.pt")
```

### Run Tests
```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_video_processor.py

# Run with coverage
pytest --cov=hetmaps_cv --cov-report=html

# Verbose output
pytest -v

# Stop on first failure
pytest -x
```

## 📚 Documentation

### Update README
- Keep examples up-to-date
- Add new features to overview
- Update version numbers

### Add API Documentation
```python
"""
heatmaps_cv.processors.video_processor
======================================

Video processing and person tracking module.

Example:
    >>> from hetmaps_cv import VideoStopEventProcessor
    >>> processor = VideoStopEventProcessor(pose_model_path="yolov8n-pose.pt")
    >>> results = processor.process_video("video.mp4", "output/")
"""
```

## 🔄 Pull Request Process

1. **Update documentation** - Keep docs in sync with code
2. **Run tests** - Ensure all tests pass: `pytest`
3. **Check code quality** - Run linters: `black`, `flake8`, `mypy`
4. **Link issues** - Reference any related issues
5. **Describe changes** - Clearly explain what you changed and why
6. **Request review** - Ask maintainers to review your PR

### PR Template
```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Related Issues
Fixes #123

## Testing
- [ ] Added new tests
- [ ] All tests pass
- [ ] Tested on [OS/GPU]

## Checklist
- [ ] Code follows style guide
- [ ] Documentation updated
- [ ] No new warnings introduced
- [ ] Changes are backward compatible
```

## ✨ Commit Message Convention

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <subject>

<body>

<footer>
```

### Types
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style (no logic change)
- `refactor`: Code refactoring
- `perf`: Performance improvement
- `test`: Test changes
- `chore`: Build, dependencies, etc.

### Examples
```
feat(video_processor): add RGB face detection support
fix(heatmap): resolve memory leak in image processing
docs(readme): update installation instructions
refactor(calibration): simplify homography computation
test(processor): add test cases for edge cases
```

## 🚀 Release Process

Maintainers will:
1. Update version in `pyproject.toml`
2. Create annotated git tag
3. Build and publish to PyPI
4. Create GitHub release with changelog

## ❓ Questions?

- **Documentation**: Check [README.md](README.md)
- **Discussions**: Open a GitHub Discussion
- **Issues**: Search existing issues for answers
- **Email**: Contact maintainers via GitHub

## 📜 License

By contributing, you agree that your contributions will be licensed under the MIT License.

Thank you for making Hetmaps CV Core better! 🎉
