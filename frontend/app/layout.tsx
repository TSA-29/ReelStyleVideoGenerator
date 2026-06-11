import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ReelStyle Series Generator",
  description: "Generate connected AI video segments with strict 15-second checks.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
