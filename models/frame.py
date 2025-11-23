"""Frame data model for workspace images"""

from typing import Optional
import pygame


class Frame:
    """Represents a frame/image in the workspace"""
    
    def __init__(self, image: pygame.Surface, x: float = 0.0, y: float = 0.0, 
                 width: Optional[float] = None, height: Optional[float] = None,
                 selected: bool = False):
        self.image = image
        self.x = x
        self.y = y
        self.width = width if width is not None else float(image.get_width())
        self.height = height if height is not None else float(image.get_height())
        self.selected = selected
    
    def to_dict(self) -> dict:
        """Convert frame to dictionary (for backward compatibility)"""
        return {
            'image': self.image,
            'x': self.x,
            'y': self.y,
            'width': self.width,
            'height': self.height,
            'selected': self.selected
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'Frame':
        """Create frame from dictionary"""
        return cls(
            image=data['image'],
            x=data.get('x', 0.0),
            y=data.get('y', 0.0),
            width=data.get('width'),
            height=data.get('height'),
            selected=data.get('selected', False)
        )

