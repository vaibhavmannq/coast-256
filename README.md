# Coast in 256 colours

**[Open it](https://vaibhavmannq.github.io/coast-256/)** · [the same coast in 3D](https://vaibhavmannq.github.io/coast/)

![A sea arch at night with the full moon in its opening and lanterns floating out to sea](og.png)

Four pixel paintings of one coast, over one day and one night: the falls, the inlet, the cove and the arch.
Fifteen things are hidden in them, and each shows only at its own hour.

## Nothing moves

Each painting is one still picture of 640 × 400 dots. A dot holds a number from 0 to 255, and that number never changes.
What changes is the list of 256 colours the numbers point to.

- **Moving water, wind and lanterns:** some colours in the list are passed round in a circle, so light seems to travel through dots that stay where they are.
- **The time of day:** every hour has its own list, and the page blends from one to the next.
- **Hidden things:** a hidden thing has its own numbers, which wear exactly the colours of what lies beneath it until its hour comes.

The technique is colour cycling, and this project was made after the work of **Mark Ferrari**, its master. All pictures here are new; none of his artwork is in this repository.

## How it is made

The pictures are painted by code, with Python, NumPy, SciPy and Pillow. The cliffs and the arch are sculpted as 3D shapes first; for the falls, the inlet and the cove, Blender works out where the light falls on them.

| Part | What it does |
| --- | --- |
| `paint.py`, `inlet/`, `cove/`, `arch/` | paint the falls and the other three pictures |
| `sculpt/`, `solid.py`, `kit.py` | shapes, light and the shared brushes |
| `page.html` | the page that plays one picture |
| `journey/` | joins all four into `index.html` |
| `ghosts.py` | measures whether the hidden things at the falls can be seen too early |

```
python build.py          # the falls
python inlet/build.py    # and cove/build.py, arch/build.py
python journey/build.py  # joins them into index.html
```

`index.html` is the whole site: one file, no libraries, no network requests after it has loaded.

Made by [Vaibhav Mann](https://vaibhavmannq.github.io/).
