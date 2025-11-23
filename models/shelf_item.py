"""Shelf item data model"""

from typing import Optional
import pygame


class ShelfItem:
    """Represents an item on a shelf (top or bottom)"""
    
    def __init__(self, image: pygame.Surface, width: float, height: float,
                 rel_x: Optional[float] = None, rel_y: Optional[float] = None):
        self.image = image
        self.width = width
        self.height = height
        # rel_x and rel_y are only for bottom shelf items (position relative to stage)
        self.rel_x = rel_x
        self.rel_y = rel_y
    
    def to_dict(self) -> dict:
        """Convert shelf item to dictionary"""
        result = {
            'image': self.image,
            'width': self.width,
            'height': self.height
        }
        if self.rel_x is not None:
            result['rel_x'] = self.rel_x
        if self.rel_y is not None:
            result['rel_y'] = self.rel_y
        return result
    
    @classmethod
    def from_dict(cls, data: dict) -> 'ShelfItem':
        """Create shelf item from dictionary"""
        return cls(
            image=data['image'],
            width=data['width'],
            height=data['height'],
            rel_x=data.get('rel_x'),
            rel_y=data.get('rel_y')
        )

