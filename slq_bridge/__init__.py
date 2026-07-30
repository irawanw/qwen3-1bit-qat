"""slq_bridge: measurement-first weight-only quantization bridge for Qwen3-1.7B.

Milestone: find the lowest weight-only precision that is statistically lossless
for this exact checkpoint (see LOSSLESS-BRIDGE-RECIPE.md). Nothing in this
package trains anything; it quantizes, measures, and reports.
"""

__version__ = "0.1.0"
