# Animation Editor Refactoring Plan

## Current Issues
- 1851 lines in single file
- 1300+ line main loop
- All state in global variables
- Button handling scattered
- Drawing code mixed with logic
- Hard to add new features (brushes, tools, etc.)

## Proposed Structure

```
animation_editor_2/
├── main.py                 # Entry point, minimal code
├── config.py              # Constants and configuration
├── models/
│   ├── __init__.py
│   ├── frame.py           # Frame data model
│   ├── shelf.py           # Shelf item data model
│   └── animation.py       # Animation data model
├── ui/
│   ├── __init__.py
│   ├── button.py          # Button component
│   ├── scrollbar.py       # Scrollbar component
│   └── workspace.py       # Workspace/canvas component
├── tools/
│   ├── __init__.py
│   ├── base_tool.py       # Base tool interface
│   ├── select_tool.py     # Selection tool
│   └── brush_tool.py      # Brush tool (future)
├── sam2/
│   ├── __init__.py
│   └── segmentation.py    # SAM-2 segmentation logic
├── handlers/
│   ├── __init__.py
│   ├── event_handler.py   # Main event handling
│   ├── button_handler.py  # Button click handling
│   └── mouse_handler.py   # Mouse interaction handling
├── renderer/
│   ├── __init__.py
│   └── renderer.py        # All drawing code
└── app.py                 # Main application class
```

## Benefits
1. **Modularity**: Each component has a single responsibility
2. **Testability**: Easy to test individual components
3. **Extensibility**: Add new tools/features without touching existing code
4. **Maintainability**: Find and fix bugs faster
5. **Type Safety**: Can add type hints more easily
6. **Linter Friendly**: Smaller files, clearer structure

## Migration Strategy
1. Create new structure alongside existing code
2. Move code incrementally
3. Test after each migration
4. Keep old code until new structure is complete
5. Update imports gradually

