# Open the editor on a video. Set VIDEOEDITOR_FOOTAGE to the file, or pass a path.
using VideoEditor

player = Player(ENV["VIDEOEDITOR_FOOTAGE"])

# With RayMakie loaded and registered, scene clips can be raytraced:
#
#   using RayMakie
#   VideoEditor.usebackend!(RayMakie)
#   player = Player("film.videoedit")
