This is really for me to remember what I need to do but feel free to read up on it.

### Build & Notarize
1. Create Archive from XCode
   1. Product > Archive
   2. Distribute App > Developer ID > Upload to Apple
   3. After app is code signed & notarized, export app
2. Create dmg: `create-dmg "./Mochi Diffusion.app"`
3. Notarize dmg: `xcrun notarytool submit "./Mochi Diffusion.dmg" --keychain-profile "AC_PASSWORD" --wait`

### Publish Update
1. Create release on GitHub
2. Retrieve release `published_at` date from [here](https://api.github.com/repos/godly-devotion/mochi-diffusion/releases)
3. Cryptographically sign update: `./bin/sign_update "./Mochi Diffusion.dmg"`
4. Update `appcast.xml` with date and signature info