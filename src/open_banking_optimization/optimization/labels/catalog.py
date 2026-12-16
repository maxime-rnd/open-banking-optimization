"""Synthetic merchant taxonomy. IDs must match the training vocabulary."""

CATALOG = {
    "groceries": (
        "Food for home use",
        "Supermarkets and food markets selling ingredients for later preparation",
        "vegetables, dairy, packaged food",
        "prepared restaurant meals",
        "Choose for ingredients even if the shop has a cafe",
    ),
    "dining": (
        "Prepared meals and beverages",
        "Restaurants, cafes and take-away services selling ready-to-eat food",
        "coffee shops, bistros, takeaway",
        "supermarket ingredients",
        "Choose for prepared food even if sold inside a market",
    ),
    "transport": (
        "Travel and mobility",
        "Passenger transport, bike rentals and public transit services",
        "bus, train, shared bicycles",
        "movie tickets",
        "Classify transport tickets by journey rather than leisure activity",
    ),
    "entertainment": (
        "Leisure and media",
        "Movies, concerts, games and digital entertainment subscriptions",
        "cinema, video streaming, music",
        "transit passes",
        "Choose for access to media or a show rather than travel to it",
    ),
}


def definitions(mode, labels):
    if mode == "bare":
        return None
    if set(labels) != set(CATALOG):
        raise ValueError("Provide the matching merchant taxonomy")
    result = {}
    for key in labels:
        short, long, positive, negative, contrast = CATALOG[key]
        result[key] = {
            "short": short,
            "long": long,
            "positive": long + ". Includes " + positive,
            "negative": long + ". Excludes " + negative,
            "contrast": long + ". " + contrast,
        }[mode]
    return result
