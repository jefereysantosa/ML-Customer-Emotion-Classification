TEXT_COLUMN = "Customer Review"
TARGET_COLUMN = "Emotion"
GROUP_COLUMN = "Product Name"
RATING_COLUMN = "Customer Rating"
SENTIMENT_COLUMN = "Sentiment"

EMOTIONS = ("Happy", "Love", "Anger", "Fear", "Sadness")
CATEGORICAL_METADATA_COLUMNS = ("Category", "Location")
NUMERIC_COLUMNS = (
    "Price",
    "Overall Rating",
    "Number Sold",
    "Total Review",
    RATING_COLUMN,
)
METADATA_COLUMNS = (
    "Category",
    "Location",
    "Price",
    "Overall Rating",
    "Number Sold",
    "Total Review",
)
REQUIRED_COLUMNS = (
    "Category",
    GROUP_COLUMN,
    *METADATA_COLUMNS[1:],
    RATING_COLUMN,
    TEXT_COLUMN,
    SENTIMENT_COLUMN,
    TARGET_COLUMN,
)
